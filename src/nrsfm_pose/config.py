"""Model configuration for the single-view NRSfM network.

The original repositories configured the network through a loosely-typed
``Struct`` built from a dict of keyword arguments. Here it is a frozen
dataclass so the contract is explicit and the values that the released
checkpoints were trained with are the defaults.

The shipped checkpoints (``3/4/5_cameras_random.pt``) were all trained with the
same architecture; their ``exp_id`` reads ``atoms2048_bottleneck32_dic7``,
which is exactly the default below.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NRSfMConfig:
    """Architecture hyper-parameters of the deep dictionary NRSfM network.

    Attributes:
        num_points: Number of skeleton joints. Joint order is checkpoint metadata,
            not something that can be inferred from the weight dimensions.
        num_atoms: Width of the first / largest dictionary layer.
        num_dictionaries: Number of hierarchical dictionary blocks. The encoder
            has this many ConvTranspose layers; the decoder mirrors them with
            tied weights.
        num_atoms_bottleneck: Width of the smallest (bottleneck) dictionary
            layer. Must equal ``num_atoms / 2**(num_dictionaries-1)`` when
            ``exp_atom_decrease`` is True.
        exp_atom_decrease: If True the dictionary widths halve every block
            (2048, 1024, ..., 32). This is what the checkpoints use.
        block_height: Rows of a measurement block — 3, the dimensionality of the
            recovered structure (X, Y, Z).
        block_width: Columns of a measurement block — 2, the dimensionality of
            an orthographic image observation (u, v).
    """

    num_points: int = 17
    num_atoms: int = 2048
    num_dictionaries: int = 7
    num_atoms_bottleneck: int = 32
    exp_atom_decrease: bool = True
    block_height: int = 3
    block_width: int = 2

    # --- compatibility shims -------------------------------------------------
    # The ported network code reads these UPPER_CASE names (as the original did).
    @property
    def BLOCK_HEIGHT(self) -> int:  # noqa: N802 - kept for architectural fidelity
        return self.block_height

    @property
    def BLOCK_WIDTH(self) -> int:  # noqa: N802
        return self.block_width

    def __post_init__(self) -> None:
        if self.exp_atom_decrease:
            expected = self.num_atoms // (2 ** (self.num_dictionaries - 1))
            if expected != self.num_atoms_bottleneck:
                raise ValueError(
                    "Inconsistent config: with exp_atom_decrease, "
                    f"num_atoms_bottleneck must be {expected}, "
                    f"got {self.num_atoms_bottleneck}."
                )

    @classmethod
    def from_state_dict(cls, state: dict) -> "NRSfMConfig":
        """Infer the architecture from a checkpoint's own weight shapes.

        Makes the loader independent of any hard-coded dims or checkpoint naming
        (the repo references a ``*_fixed.pt`` it does not ship and ships
        ``*_random.pt`` — treat the names as untrusted and read the truth from
        the weights). Handles a ``module.`` (DataParallel) prefix.
        """
        s = {k.replace("module.", "", 1): v for k, v in state.items()}
        try:
            enc0 = s["encoder_layers.0.weight"]  # (num_points, num_atoms, BH, 1)
            coef = s["coef_layer.weight"]  # (bottleneck, bottleneck, BH, BW)
        except KeyError as e:
            raise ValueError(f"not an NRSfM state dict (missing {e})") from e

        num_points, num_atoms, block_height, _ = (int(x) for x in enc0.shape)
        bottleneck = int(coef.shape[0])
        block_width = int(coef.shape[3])
        n_dict = sum(
            1 for k in s if k.startswith("encoder_layers.") and k.endswith(".weight")
        )
        exp = num_atoms // (2 ** (n_dict - 1)) == bottleneck
        return cls(
            num_points=num_points,
            num_atoms=num_atoms,
            num_dictionaries=n_dict,
            num_atoms_bottleneck=bottleneck,
            exp_atom_decrease=exp,
            block_height=block_height,
            block_width=block_width,
        )


# The configuration the released checkpoints were trained with.
DEFAULT_CONFIG = NRSfMConfig()
