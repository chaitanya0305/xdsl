from typing import Any, cast

from xdsl.dialects import affine
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    ReturnedValues,
    impl,
    impl_terminator,
    register_impls,
)
from xdsl.interpreters.builtin import scalar_attr
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.ir.affine import AffineMap


def _eval_map(affine_map: AffineMap, operands: tuple[Any, ...]) -> tuple[int, ...]:
    """
    Evaluate `affine_map` on its operands, the first `num_dims` of which are its
    dimensions and the rest its symbols.
    """
    values = tuple(operand.value.data for operand in operands)
    num_dims = affine_map.num_dims
    return affine_map.eval(values[:num_dims], values[num_dims:])


@register_impls
class AffineFunctions(InterpreterFunctions):
    @impl(affine.StoreOp)
    def run_store(
        self, interpreter: Interpreter, op: affine.StoreOp, args: tuple[Any, ...]
    ):
        value, memref, *affine_dims = args

        affine_map = op.map

        assert affine_map is not None
        memref = cast(ShapedArray[Any], memref)
        indices = _eval_map(affine_map.data, tuple(affine_dims))
        memref.store(indices, value.value.data)

        return ()

    @impl(affine.LoadOp)
    def run_load(
        self, interpreter: Interpreter, op: affine.LoadOp, args: tuple[Any, ...]
    ):
        memref, *affine_dims = args

        affine_map = op.map

        assert affine_map is not None
        memref = cast(ShapedArray[Any], memref)
        indices = _eval_map(affine_map.data, tuple(affine_dims))
        value = memref.load(indices)

        return (scalar_attr(value, op.results[0].type, interpreter.index_bitwidth),)

    @impl(affine.ForOp)
    def run_for(
        self, interpreter: Interpreter, op: affine.ForOp, args: tuple[Any, ...]
    ):
        assert not args, "Arguments not supported yet"
        assert not op.results, "Results not supported yet"

        lower_bound = op.lowerBoundMap.data.eval([], [])
        upper_bound = op.upperBoundMap.data.eval([], [])
        assert len(lower_bound) == 1
        assert len(upper_bound) == 1

        lower_bound = lower_bound[0]
        upper_bound = upper_bound[0]
        step = op.step.value.data

        for i in range(lower_bound, upper_bound, step):
            for_results = interpreter.run_ssacfg_region(
                op.body,
                (
                    scalar_attr(
                        i, op.body.block.args[0].type, interpreter.index_bitwidth
                    ),
                ),
            )
            if for_results:
                raise NotImplementedError("affine block results not supported yet")

        return ()

    @impl(affine.ApplyOp)
    def run_apply(
        self, interpreter: Interpreter, op: affine.ApplyOp, args: tuple[Any, ...]
    ):
        values = _eval_map(op.map.data, args)
        return tuple(
            scalar_attr(value, result.type, interpreter.index_bitwidth)
            for value, result in zip(values, op.results, strict=True)
        )

    @impl_terminator(affine.YieldOp)
    def run_yield(
        self, interpreter: Interpreter, op: affine.YieldOp, args: tuple[Any, ...]
    ):
        return ReturnedValues(args), ()
