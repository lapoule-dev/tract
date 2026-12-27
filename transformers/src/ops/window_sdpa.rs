//! The attention of models whose tokens look back a fixed number of positions, in all their layers or
//! in some of them, as those of Gemma.

use tract_nnef::internal::*;

use crate::ops::flash_sdpa::FlashSdpaOp;
use crate::ops::inplace_kv_cache::fuse_inplace_kv_sdpa;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(dump);
    registry.register_primitive(
        "tract_transformers_window_sdpa",
        &[
            TypeName::Scalar.tensor().named("q"),
            TypeName::Scalar.tensor().named("k"),
            TypeName::Scalar.tensor().named("v"),
            TypeName::Integer.named("window"),
            TypeName::Scalar.named("scale"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        load,
    );
}

fn dump(ast: &mut IntoAst, node: &TypedNode, op: &WindowSdpa) -> TractResult<Option<Arc<RValue>>> {
    let inputs: Vec<_> = node.inputs.iter().map(|input| ast.mapping[input].clone()).collect();
    let mut attributes = vec![("window", numeric(op.window))];
    if let Some(scale) = op.scale {
        attributes.push(("scale", numeric(scale)));
    }
    Ok(Some(invocation("tract_transformers_window_sdpa", &inputs, &attributes)))
}

fn load(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let inputs = ["q", "k", "v"].map(|name| invocation.named_arg_as(builder, name));
    let inputs = inputs.into_iter().collect::<TractResult<TVec<OutletId>>>()?;
    let window: usize = invocation.named_arg_as(builder, "window")?;
    let scale: Option<f32> = invocation.get_named_arg_as(builder, "scale")?;
    ensure!(window > 0, "A window of no position");
    builder.wire(WindowSdpa { window, scale }, &inputs)
}

/// Scaled dot-product attention of `[Q, K, V]`, each `[B, H, S, D]`, where a query sees its own
/// position and those before, `window` of them at most. Its position is counted from the end: the
/// last query is at the last key.
///
/// An operator apart from [`Sdpa`]: a backend that does not know of windows leaves it alone, rather
/// than compute something else.
///
/// [`Sdpa`]: crate::ops::sdpa::Sdpa
#[derive(Clone, Debug, PartialEq)]
pub struct WindowSdpa {
    pub window: usize,
    /// One over the square root of `D` if it is not given.
    pub scale: Option<f32>,
}
impl Eq for WindowSdpa {}

impl WindowSdpa {
    fn flash(&self) -> FlashSdpaOp {
        FlashSdpaOp { causal: true, window: Some(self.window), scale: self.scale }
    }
}

impl Op for WindowSdpa {
    fn name(&self) -> StaticName {
        "WindowSdpa".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("window={}, scale={:?}", self.window, self.scale)])
    }

    op_as_typed_op!();
}

impl EvalOp for WindowSdpa {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.flash().eval(ctx, inputs)
    }
}

impl TypedOp for WindowSdpa {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(
            inputs.len() == 3,
            "An attention with a window takes queries, keys and values only"
        );
        self.flash().output_facts(inputs)
    }

    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if let Some(patch) = fuse_inplace_kv_sdpa(model, node, self.flash())? {
            return Ok(Some(patch));
        }
        TypedModelPatch::replace_single_op(model, node, &node.inputs, self.flash()).map(Some)
    }

    as_op!();
}
