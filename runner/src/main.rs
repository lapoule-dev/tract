//! runner model FILE SHAPE THREADS SECONDS [OUTPUT]   times whole runs of a model: median and best, in ms
//! runner kern check|time                             the 8x8 int8 kernels on packed operands
//! runner list                                        the int8 products of a model: FILE SHAPE
use std::time::Instant;
use tract_core::internal::*;
use tract_linalg::mmm::*;
use tract_linalg::multithread::*;
use tract_onnx::prelude::{InferenceFact, InferenceModelExt};

fn load(file: &str, shape: &str) -> TractResult<(TypedModel, TVec<TValue>)> {
    let shape: Vec<usize> = shape.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    let len = shape.iter().product::<usize>();
    let mut model = tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true).model_for_path(file)?;
    let mut values = tvec!();
    for ix in 0..model.input_outlets()?.len() {
        let outlet = model.input_outlets()?[ix];
        let name = model.node(outlet.node).name.clone();
        let mut seed = 12345u64;
        let mut random = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
        let value: Tensor = if shape.len() == 2 {
            let item = |r: u64| if name.contains("mask") { 1 } else if name.contains("type") { 0 } else { 1000 + (r % 28000) as i64 };
            Tensor::from_shape(&shape, &(0..len).map(|_| item(random())).collect::<Vec<i64>>())?
        } else {
            Tensor::from_shape(&shape, &(0..len).map(|_| (random() % 4001) as f32 / 1000. - 2.).collect::<Vec<f32>>())?
        };
        model.set_input_fact(ix, InferenceFact::dt_shape(value.datum_type(), &shape))?;
        values.push(value.into_tvalue());
    }
    Ok((model.into_optimized()?, values))
}

fn kernels(check: bool) {
    for name in ["avx512amx_mmm_i32_8x8", "avx512vnni_mmm_i32_8x8", "avxvnni_mmm_i32_8x8", "avx2_mmm_i32_8x8"] {
        let Some(mm) = tract_linalg::MmmDispatch::native().runnable().iter().find(|k| k.name() == name).cloned() else { eprintln!("{name}: not on this machine"); continue };
        let mut sizes = vec![(512usize, 512usize, 64usize), (512, 256, 64), (256, 256, 1024), (1024, 256, 1024)];
        if check { sizes.extend([(13, 37, 21), (8, 4, 8), (7, 5, 3), (65, 130, 71)]) }
        for (m, k, n) in sizes {
            let va: Vec<i8> = (0..k * m).map(|i| (i * 7919 % 256) as u8 as i8).collect();
            let vb: Vec<i8> = (0..k * n).map(|i| (i * 104729 % 255) as u8 as i8).collect();
            let pa = mm.packings()[1].0.prepare_one(&Tensor::from_shape(&[k, m], &va).unwrap(), 0, 1).unwrap();
            let pb = mm.packings()[1].1.prepare_one(&Tensor::from_shape(&[k, n], &vb).unwrap(), 0, 1).unwrap();
            let mut naive = vec![0i32; if check { m * n } else { 0 }];
            if check { for p in 0..k { for i in 0..m { let x = va[p * m + i] as i32; for j in 0..n { naive[i * n + j] += x * vb[p * n + j] as i32 } } } }
            for along in ["n", "m"] {
                let (shape, axes) = if along == "n" { ([m, n], (0, 1)) } else { ([n, m], (1, 0)) };
                let mut c = Tensor::zero::<i32>(&shape).unwrap();
                let mut times = vec![];
                // SAFETY: `c` has the shape of the product, and lives through it.
                unsafe {
                    let store = mm.c_view(Some(axes.0), Some(axes.1)).wrap(&mut c.view_mut());
                    let mut scratch = mm.allocate_scratch_space();
                    let start = Instant::now();
                    while times.is_empty() || (!check && start.elapsed().as_millis() < 150) {
                        let ops = [FusedSpec::AddMatMul { a: AsInputValue::Borrowed(&*pa), b: AsInputValue::Borrowed(&*pb), packing: 1 }, FusedSpec::Store(store)];
                        let one = Instant::now();
                        mm.run_with_scratch_space(m, n, &mut *scratch, &ops).unwrap();
                        times.push(one.elapsed().as_secs_f64() * 1e6);
                    }
                }
                if check {
                    let plain = c.try_as_plain_ram().unwrap();
                    let c = plain.as_slice::<i32>().unwrap();
                    let wrong = (0..m * n).filter(|&x| naive[x] != if along == "n" { c[x] } else { c[x % n * m + x / n] }).count();
                    println!("{name} {m}x{k}x{n} {along} wrong items: {wrong}");
                } else {
                    times.sort_by(f64::total_cmp);
                    println!("{name} {m}x{k}x{n} {along} {:.2} {:.2}", times[times.len() / 2], times[0]);
                }
            }
        }
    }
}

fn main() -> TractResult<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a[0].as_str() {
        "kern" => kernels(a[1] == "check"),
        "list" => {
            for node in &load(&a[1], &a[2])?.0.nodes {
                if node.op.name() == "OptMatMul" { println!("{:?} {}", node.outputs[0].fact.shape, node.op.info()?.join(" ")) }
            }
        }
        _ => {
            let (threads, seconds): (usize, f64) = (a[3].parse()?, a[4].parse()?);
            let (model, values) = load(&a[1], &a[2])?;
            let mut state = model.into_runnable()?.spawn()?;
            let executor = if threads == 1 { Executor::SingleThread } else { Executor::multithread(threads) };
            multithread_tract_scope(executor, || -> TractResult<()> {
                let mut out = tvec!();
                for _ in 0..5 { out = state.run(values.clone())? }
                let (mut times, start) = (vec![], Instant::now());
                while start.elapsed().as_secs_f64() < seconds {
                    let one = Instant::now();
                    state.run(values.clone())?;
                    times.push(one.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(f64::total_cmp);
                if let Some(file) = a.get(5) { std::fs::write(file, out[0].as_bytes())? }
                println!("{} {}", times[times.len() / 2], times[0]);
                Ok(())
            })?
        }
    }
    Ok(())
}
