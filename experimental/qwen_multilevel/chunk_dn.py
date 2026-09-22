"""Pure DeltaNet operator names for the two RSA state layouts.

Without a decay gate, transposing the external RSA state introduces no
different gating direction.  Both stages are therefore exactly FLA's same
chunk-parallel DeltaNet kernel:

    H_t = H_{t-1} + beta_t k_t (v_t - k_t^T H_{t-1})^T
    o_t = scale q_t^T H_t

The first stage uses H[D,M] and the second uses H[M,D].
"""

from fla.ops.delta_rule import chunk_delta_rule


# Object aliases intentionally guarantee identical Triton launches, numerical
# behavior and autograd overhead for the two non-square state orientations.
chunk_dn_transpose = chunk_delta_rule
chunk_dn = chunk_delta_rule


__all__ = ["chunk_dn_transpose", "chunk_dn"]
