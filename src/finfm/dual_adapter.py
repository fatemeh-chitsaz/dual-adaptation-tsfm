"""Dual Adaptation: Generalizer Adapter + Identity Signature on a frozen TimesFM.

* **Generalizer Adapter** -- a bottleneck MLP (1280 -> 64 -> 1280, Swish) with a
  residual connection, inserted right after TimesFM's input residual block.
  It learns temporal patterns shared by all stocks.
* **Identity Signature** -- a learned embedding per stock (one-hot -> 1280-d),
  added to the patch tokens before the Generalizer. It carries asset-specific
  context so that the Generalizer does not overfit to one stock's noise.

Only these two modules are trained (~293K parameters); the 200M backbone is
frozen. Module / parameter names match the released checkpoints
(``core_layer/adapter/{down_proj,up_proj,stock_embed}``).
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax.numpy as jnp
from praxis import base_layer, base_model, pax_fiddle, py_utils, pytypes
from praxis.layers import activations, embedding_softmax, linears, normalizations, transformers
from timesfm import patched_decoder

from . import config

NestedMap = py_utils.NestedMap
JTensor = pytypes.JTensor
LayerTpl = pax_fiddle.Config[base_layer.BaseLayer]
template_field = base_layer.template_field

#: Regex that freezes everything except the adapter modules.
DUAL_EXCLUSION = [r"^(?!.*adapter).*"]


class DualAdapterLayer(base_layer.BaseLayer):
    """Identity Signature (stock embedding) followed by the Generalizer Adapter.

    Attributes:
      use_generalizer: add the bottleneck MLP (Generalizer Adapter).
      use_signature: add the per-stock embedding (Identity Signature).
    """

    input_dims: int = 0
    hidden_dims: int = 64
    output_dims: int = 0
    num_stocks: int = 100
    use_generalizer: bool = True
    use_signature: bool = True

    def setup(self):
        if self.use_generalizer:
            self.create_child(
                "down_proj",
                pax_fiddle.Config(
                    linears.FeedForward,
                    input_dims=self.input_dims,
                    output_dims=self.hidden_dims,
                    activation_tpl=pax_fiddle.Config(activations.Swish),
                ),
            )
            self.create_child(
                "up_proj",
                pax_fiddle.Config(
                    linears.FeedForward,
                    input_dims=self.hidden_dims,
                    output_dims=self.output_dims,
                    activation_tpl=pax_fiddle.Config(activations.Identity),
                ),
            )
        if self.use_signature:
            self.create_child(
                "stock_embed",
                pax_fiddle.Config(
                    embedding_softmax.Embedding,
                    num_classes=self.num_stocks,
                    input_dims=self.input_dims,
                ),
            )

    def __call__(self, x: JTensor, stock_ids: Optional[JTensor] = None) -> JTensor:
        if self.use_signature:
            signature = self.stock_embed(stock_ids.squeeze(-1))      # [B, D]
            x = x + jnp.broadcast_to(signature[:, None, :], x.shape)  # [B, N, D]
        if self.use_generalizer:
            x = x + self.up_proj(self.down_proj(x))
        return x


class PatchedDecoderWithDualAdapter(patched_decoder.PatchedTimeSeriesDecoder):
    """TimesFM decoder with the dual adapter after ``input_ff_layer``."""

    adapter_hidden_dims: int = 64
    num_stocks: int = 100
    use_generalizer: bool = True
    use_signature: bool = True

    def setup(self) -> None:
        super().setup()
        self.create_child(
            "adapter",
            pax_fiddle.Config(
                DualAdapterLayer,
                input_dims=self.model_dims,
                output_dims=self.model_dims,
                hidden_dims=self.adapter_hidden_dims,
                num_stocks=self.num_stocks,
                use_generalizer=self.use_generalizer,
                use_signature=self.use_signature,
            ),
        )

    def _stock_ids(self, batch_size: int) -> JTensor:
        # Stock ids exactly as in the paper's notebooks: [0..S-1] each repeated
        # batch_size // S times, i.e. ids follow ``jnp.repeat`` order.
        per_stock = batch_size // self.num_stocks
        return jnp.repeat(jnp.arange(self.num_stocks), per_stock)[:, None]

    def _preprocess_input(
        self,
        input_ts: JTensor,
        input_padding: JTensor,
        pos_emb: Optional[JTensor] = None,
    ) -> Tuple[JTensor, JTensor, Optional[Tuple[JTensor, JTensor]], JTensor]:
        model_input, padding, stats, inputs = super()._preprocess_input(
            input_ts, input_padding, pos_emb
        )
        stock_ids = self._stock_ids(model_input.shape[0]) if self.use_signature else None
        return self.adapter(model_input, stock_ids), padding, stats, inputs


class DualAdapterFinetuneModel(base_model.BaseModel):
    """PAX model: pads the context, runs the decoder, computes the loss.

    The optimised loss is the MSE of the median (q=0.5) head; the point
    forecasts are also returned (key ``values``) for evaluation.
    """

    core_layer_tpl: LayerTpl = template_field(PatchedDecoderWithDualAdapter)
    freq: int = 0

    def setup(self) -> None:
        self.create_child("core_layer", self.core_layer_tpl)

    def compute_predictions(self, input_batch: NestedMap) -> NestedMap:
        input_ts = input_batch["input_ts"]
        context_len = input_ts.shape[1]
        patch_len = self.core_layer_tpl.patch_len
        context_pad = ((context_len + patch_len - 1) // patch_len) * patch_len - context_len
        input_padding = jnp.pad(jnp.zeros_like(input_ts), [(0, 0), (context_pad, 0)], constant_values=1)
        input_ts = jnp.pad(input_ts, [(0, 0), (context_pad, 0)])
        freq = jnp.ones([input_ts.shape[0], 1], dtype=jnp.int32) * self.freq
        return self.core_layer(NestedMap(input_ts=input_ts, input_padding=input_padding, freq=freq))

    def compute_loss(self, prediction_output: NestedMap, input_batch: NestedMap):
        actual_ts = input_batch["actual_ts"]
        pred_ts = prediction_output["output_ts"][:, -1, 0 : actual_ts.shape[1], :]
        mse = jnp.mean(jnp.square(pred_ts[:, :, config.MEDIAN_QUANTILE_INDEX] - actual_ts))
        weight = jnp.array(1.0, dtype=jnp.float32)
        return {"avg_qloss": (mse, weight), "values": (actual_ts, pred_ts[:, :, 0])}, NestedMap()


def build_model(
    use_generalizer: bool = True,
    use_signature: bool = True,
    adapter_hidden_dims: int = 64,
    num_stocks: int = 100,
):
    """PAX config of TimesFM-200m + dual adapter (``use_*`` flags = ablations)."""
    return pax_fiddle.Config(
        DualAdapterFinetuneModel,
        core_layer_tpl=pax_fiddle.Config(
            PatchedDecoderWithDualAdapter,
            horizon_len=config.OUTPUT_PATCH_LEN,
            patch_len=config.INPUT_PATCH_LEN,
            model_dims=config.MODEL_DIMS,
            hidden_dims=config.MODEL_DIMS,
            residual_block_tpl=pax_fiddle.Config(patched_decoder.ResidualBlock),
            quantiles=patched_decoder.DEFAULT_QUANTILES,
            use_freq=True,
            stacked_transformer_params_tpl=pax_fiddle.Config(
                transformers.StackedTransformer,
                num_heads=config.NUM_HEADS,
                num_layers=config.NUM_LAYERS,
                transformer_layer_params_tpl=pax_fiddle.Config(
                    transformers.Transformer,
                    ln_tpl=pax_fiddle.Config(normalizations.RmsNorm),
                ),
            ),
            adapter_hidden_dims=adapter_hidden_dims,
            num_stocks=num_stocks,
            use_generalizer=use_generalizer,
            use_signature=use_signature,
        ),
    )


def copy_backbone_weights(states, tfm):
    """Puts the pretrained TimesFM weights into the (frozen) backbone."""
    pretrained = tfm._train_state.mdl_vars["params"]
    core = states.mdl_vars["params"]["core_layer"]
    for name in ("freq_emb", "horizon_ff_layer", "input_ff_layer", "stacked_transformer_layer"):
        core[name] = pretrained[name]
    return states
