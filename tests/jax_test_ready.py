"""Synchronize both result buffers and validation callbacks in JAX tests."""

import jax

try:
    from builtins import ExceptionGroup
except ImportError:
    from exceptiongroup import ExceptionGroup


def ready(result):
    # Empty buffers can be ready before validation. Conversely a failed buffer
    # can leave the same callback error pending on the effect token.
    try:
        jax.block_until_ready(result)
    except Exception as primary:
        try:
            jax.effects_barrier()
        except Exception as effect:
            if type(primary) is not type(effect) or str(primary) != str(effect):
                # An expected validation failure must not mask a second error.
                raise ExceptionGroup("JAX readiness and effects failed", [primary, effect]) from None
            if primary is not effect:
                raise primary from effect
        raise
    jax.effects_barrier()
    return result
