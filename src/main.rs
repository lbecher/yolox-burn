mod blocks;
mod bottleneck;
mod boxes;
mod darknet;
mod head;
mod pafpn;
mod weights;
mod yolox;

use std::{env, path::PathBuf, time::Instant};

use burn::tensor::{DType, Device, Tensor, TensorData, backend::Backend};
use image::{Rgb, RgbImage};

use crate::{
    boxes::{BoundingBox, postprocess},
    yolox::Yolox,
};

use burn::backend::{Cpu, Flex, NdArray, Wgpu};

#[derive(Clone, Copy, Debug)]
enum BackendChoice {
    Cpu,
    Flex,
    Wgpu,
    NdArray,
}

impl BackendChoice {
    fn platform_default() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::Flex
        } else {
            Self::Wgpu
        }
    }

    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "cpu" | "cubecl-cpu" => Ok(Self::Cpu),
            "flex" => Ok(Self::Flex),
            "wgpu" | "gpu" => Ok(Self::Wgpu),
            "ndarray" | "array" => Ok(Self::NdArray),
            _ => Err(format!(
                "Unknown backend: {value}. Expected `cpu`, `flex`, `wgpu` or `ndarray`."
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Flex => "flex",
            Self::Wgpu => "wgpu",
            Self::NdArray => "ndarray",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Precision {
    F32,
    F16,
}

impl Precision {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "f32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            _ => Err(format!(
                "Unknown precision: {value}. Expected `f32` or `f16`."
            )),
        }
    }

    fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
        }
    }
}

const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[derive(Debug)]
struct Args {
    image: PathBuf,
    output: PathBuf,
    model: String,
    target_size: Option<usize>,
    score_threshold: f32,
    iou_threshold: f32,
    warmup: usize,
    runs: usize,
    backend: BackendChoice,
    threads: Option<usize>,
    precision: Precision,
    profile: bool,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut values = env::args().skip(1);
        let mut image = None;
        let mut output = PathBuf::from("output.jpg");
        let mut model = String::from("nano");
        let mut target_size = None;
        let mut score_threshold = 0.25;
        let mut iou_threshold = 0.45;
        let mut warmup = 0;
        let mut runs = 1;
        let mut backend = BackendChoice::platform_default();
        let mut threads = if cfg!(target_arch = "aarch64") {
            Some(4)
        } else {
            None
        };
        let mut precision = Precision::F32;
        let mut profile = false;

        while let Some(arg) = values.next() {
            match arg.as_str() {
                "-i" | "--image" => image = Some(PathBuf::from(next_value(&arg, &mut values)?)),
                "-o" | "--output" => output = PathBuf::from(next_value(&arg, &mut values)?),
                "-w" | "--model" => model = next_value(&arg, &mut values)?,
                "-s" | "--size" => target_size = Some(parse(&arg, next_value(&arg, &mut values)?)?),
                "--score" => score_threshold = parse(&arg, next_value(&arg, &mut values)?)?,
                "--iou" => iou_threshold = parse(&arg, next_value(&arg, &mut values)?)?,
                "--warmup" => warmup = parse(&arg, next_value(&arg, &mut values)?)?,
                "--runs" => runs = parse(&arg, next_value(&arg, &mut values)?)?,
                "--backend" => backend = BackendChoice::parse(&next_value(&arg, &mut values)?)?,
                "-j" | "--threads" => threads = Some(parse(&arg, next_value(&arg, &mut values)?)?),
                "--precision" => precision = Precision::parse(&next_value(&arg, &mut values)?)?,
                "--profile" => profile = true,
                "-h" | "--help" => return Err(usage()),
                _ if !arg.starts_with('-') && image.is_none() => image = Some(PathBuf::from(arg)),
                _ => return Err(format!("Unknown argument: {arg}\n\n{}", usage())),
            }
        }

        if runs == 0 {
            return Err("--runs must be greater than zero".into());
        }
        if threads == Some(0) {
            return Err("--threads must be greater than zero".into());
        }
        Ok(Self {
            image: image.ok_or_else(usage)?,
            output,
            model,
            target_size,
            score_threshold,
            iou_threshold,
            warmup,
            runs,
            backend,
            threads,
            precision,
            profile,
        })
    }
}

fn next_value(name: &str, values: &mut impl Iterator<Item = String>) -> Result<String, String> {
    values
        .next()
        .ok_or_else(|| format!("Missing value for {name}"))
}

fn parse<T: std::str::FromStr>(name: &str, value: String) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("Invalid value for {name}: {value}"))
}

fn usage() -> String {
    "Usage: yolo <image> [--backend cpu|flex|wgpu|ndarray] [--threads N] [--precision f32|f16] [--profile] [-w nano|tiny|small] [-s size] [-o output] [--score 0.25] [--iou 0.45] [--warmup N] [--runs N]".into()
}

fn default_size(model: &str) -> Result<usize, String> {
    match model {
        "nano" | "n" | "tiny" | "t" => Ok(416),
        "small" | "s" => Ok(640),
        _ => Err(format!("Unknown model preset: {model}")),
    }
}

fn load_model<B: Backend>(
    model: &str,
    precision: Precision,
    device: &Device<B>,
) -> Result<Yolox<B>, String> {
    let dtype = precision.dtype();
    match model {
        "nano" | "n" => Yolox::yolox_nano_pretrained_dtype(weights::YoloxNano::Coco, dtype, device),
        "tiny" | "t" => Yolox::yolox_tiny_pretrained_dtype(weights::YoloxTiny::Coco, dtype, device),
        "small" | "s" => Yolox::yolox_s_pretrained_dtype(weights::YoloxS::Coco, dtype, device),
        _ => Err(format!("Unknown model preset: {model}")),
    }
}

/// Resize, letterbox and perform YOLOX Focus directly into a contiguous NCHW buffer.
/// This replaces the RGB canvas, HWC->CHW permutation and four tensor slices.
fn focused_input(image: &RgbImage, target: usize) -> Vec<f32> {
    let (width, height) = image.dimensions();
    let scale = target as f32 / width.max(height) as f32;
    let resized_width = (width as f32 * scale) as u32;
    let resized_height = (height as f32 * scale) as u32;
    let resized = image::imageops::resize(
        image,
        resized_width,
        resized_height,
        image::imageops::FilterType::Triangle,
    );

    let focused_size = target / 2;
    let plane = focused_size * focused_size;
    let mut output = vec![114.0; 12 * plane];
    for (x, y, pixel) in resized.enumerate_pixels() {
        let x = x as usize;
        let y = y as usize;
        let patch = match (y & 1, x & 1) {
            (0, 0) => 0, // top-left
            (1, 0) => 1, // bottom-left
            (0, 1) => 2, // top-right
            (1, 1) => 3, // bottom-right
            _ => unreachable!(),
        };
        let spatial = (y / 2) * focused_size + x / 2;
        for channel in 0..3 {
            output[(patch * 3 + channel) * plane + spatial] = pixel[channel] as f32;
        }
    }
    output
}

fn to_tensor<B: Backend>(
    data: Vec<f32>,
    target: usize,
    dtype: DType,
    device: &Device<B>,
) -> Tensor<B, 4> {
    Tensor::<B, 4>::from_data(
        TensorData::new(data, [1, 12, target / 2, target / 2]),
        (device, dtype),
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct StageTimings {
    preprocess_ms: f64,
    upload_ms: f64,
    forward_readback_ms: f64,
    postprocess_ms: f64,
}

impl StageTimings {
    fn add(&mut self, other: Self) {
        self.preprocess_ms += other.preprocess_ms;
        self.upload_ms += other.upload_ms;
        self.forward_readback_ms += other.forward_readback_ms;
        self.postprocess_ms += other.postprocess_ms;
    }

    fn divided_by(self, count: usize) -> Self {
        let count = count as f64;
        Self {
            preprocess_ms: self.preprocess_ms / count,
            upload_ms: self.upload_ms / count,
            forward_readback_ms: self.forward_readback_ms / count,
            postprocess_ms: self.postprocess_ms / count,
        }
    }
}

struct Detection {
    boxes: Vec<BoundingBox>,
    stages: StageTimings,
}

fn detect<B: Backend>(
    model: &Yolox<B>,
    image: &RgbImage,
    target_size: usize,
    score_threshold: f32,
    iou_threshold: f32,
    dtype: DType,
    device: &Device<B>,
) -> Result<Detection, String> {
    // The same scope as yolox-ncnn's detect(): resize/letterbox, tensor upload,
    // network execution, device synchronization, proposal decode and NMS.
    let started = Instant::now();
    let data = focused_input(image, target_size);
    let preprocess_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let input = to_tensor(data, target_size, dtype, device);
    let upload_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let output = model.forward_focused(input);
    let [_, _, num_outputs] = output.dims();
    let values = output
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|err| format!("Could not read model output: {err}"))?;
    let forward_readback_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let boxes = postprocess(
        &values,
        num_outputs,
        target_size,
        image.width(),
        image.height(),
        score_threshold,
        iou_threshold,
    );
    let postprocess_ms = started.elapsed().as_secs_f64() * 1000.0;

    Ok(Detection {
        boxes,
        stages: StageTimings {
            preprocess_ms,
            upload_ms,
            forward_readback_ms,
            postprocess_ms,
        },
    })
}

fn draw_boxes(mut image: RgbImage, boxes: &[BoundingBox]) -> RgbImage {
    let max_x = image.width().saturating_sub(1);
    let max_y = image.height().saturating_sub(1);
    for bbox in boxes {
        let x1 = (bbox.xmin as u32).min(max_x);
        let y1 = (bbox.ymin as u32).min(max_y);
        let x2 = (bbox.xmax as u32).min(max_x);
        let y2 = (bbox.ymax as u32).min(max_y);
        for x in x1..=x2 {
            image.put_pixel(x, y1, Rgb([255, 0, 0]));
            image.put_pixel(x, y2, Rgb([255, 0, 0]));
        }
        for y in y1..=y2 {
            image.put_pixel(x1, y, Rgb([255, 0, 0]));
            image.put_pixel(x2, y, Rgb([255, 0, 0]));
        }
    }
    image
}

fn run_backend<B: Backend>(args: &Args, image: RgbImage, target_size: usize) -> Result<(), String> {
    let device: Device<B> = Default::default();

    let load_start = Instant::now();
    let model = load_model::<B>(&args.model, args.precision, &device)?;
    println!("backend: {}", args.backend.name());
    println!("model load: {:.2?}", load_start.elapsed());

    for _ in 0..args.warmup {
        let _ = detect(
            &model,
            &image,
            target_size,
            args.score_threshold,
            args.iou_threshold,
            args.precision.dtype(),
            &device,
        )?;
    }

    let mut timings = Vec::with_capacity(args.runs);
    let mut boxes = Vec::new();
    let mut stage_totals = StageTimings::default();
    for run in 0..args.runs {
        let start = Instant::now();
        let detection = detect(
            &model,
            &image,
            target_size,
            args.score_threshold,
            args.iou_threshold,
            args.precision.dtype(),
            &device,
        )?;
        let elapsed = start.elapsed();
        boxes = detection.boxes;
        stage_totals.add(detection.stages);
        println!(
            "run {}: {:.3} ms ({} objects)",
            run + 1,
            elapsed.as_secs_f64() * 1000.0,
            boxes.len()
        );
        timings.push(elapsed.as_secs_f64() * 1000.0);
    }

    let average = timings.iter().sum::<f64>() / timings.len() as f64;
    println!("average detect (end-to-end): {average:.3} ms");
    if args.profile {
        let stages = stage_totals.divided_by(args.runs);
        println!("average stages:");
        println!("  preprocess+focus: {:.3} ms", stages.preprocess_ms);
        println!("  tensor upload:    {:.3} ms", stages.upload_ms);
        println!("  forward+readback: {:.3} ms", stages.forward_readback_ms);
        println!("  decode+nms:       {:.3} ms", stages.postprocess_ms);
    }
    println!("objects detected: {}", boxes.len());
    for bbox in &boxes {
        let class = COCO_CLASSES
            .get(bbox.class_id)
            .copied()
            .unwrap_or("unknown");
        println!(
            "{class} {:.1}% [{:.1}, {:.1}, {:.1}, {:.1}]",
            bbox.confidence * 100.0,
            bbox.xmin,
            bbox.ymin,
            bbox.xmax,
            bbox.ymax
        );
    }

    draw_boxes(image, &boxes)
        .save(&args.output)
        .map_err(|err| format!("Could not save {}: {err}", args.output.display()))?;
    println!("result saved to {}", args.output.display());
    Ok(())
}

fn run() -> Result<(), String> {
    let args = Args::parse()?;
    let target_size = args.target_size.unwrap_or(default_size(&args.model)?);
    if target_size == 0 || target_size % 32 != 0 {
        return Err("Input size must be a positive multiple of 32".into());
    }

    if let Some(threads) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|err| format!("Could not configure {threads} CPU threads: {err}"))?;
    }
    let cpu_threads = rayon::current_num_threads();
    println!("CPU threads: {cpu_threads}");
    if matches!(args.backend, BackendChoice::Wgpu) && args.threads.is_some() {
        println!("note: --threads controls CPU work; WGPU shader parallelism is GPU-managed");
    }
    if matches!(args.backend, BackendChoice::Cpu) && args.threads.is_some() {
        println!(
            "note: Burn Cpu 0.21 chooses its JIT worker count from the OS; --threads controls preprocessing"
        );
    }

    // Decode is outside the measured scope, matching cv::imread in yolox-ncnn.
    let image = image::open(&args.image)
        .map_err(|err| format!("Could not open {}: {err}", args.image.display()))?
        .to_rgb8();

    match (args.backend, args.precision) {
        (BackendChoice::Cpu, Precision::F32) => run_backend::<Cpu>(&args, image, target_size),
        (BackendChoice::Cpu, Precision::F16) => {
            run_backend::<Cpu<half::f16>>(&args, image, target_size)
        }
        (BackendChoice::Wgpu, Precision::F32) => run_backend::<Wgpu>(&args, image, target_size),
        (BackendChoice::Wgpu, Precision::F16) => {
            run_backend::<Wgpu<half::f16>>(&args, image, target_size)
        }
        (BackendChoice::NdArray, Precision::F32) => {
            run_backend::<NdArray>(&args, image, target_size)
        }
        (BackendChoice::NdArray, Precision::F16) => {
            Err("NdArray doesn't support f16; use --precision f32".into())
        }
        (BackendChoice::Flex, Precision::F32) => run_backend::<Flex>(&args, image, target_size),
        (BackendChoice::Flex, Precision::F16) => run_backend::<Flex>(&args, image, target_size),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focused_preprocessing_matches_yolox_channel_order() {
        let image = RgbImage::from_fn(4, 2, |x, y| {
            Rgb([(y * 40 + x * 3) as u8, (x + 10) as u8, (y + 20) as u8])
        });
        let focused = focused_input(&image, 4);
        let focused_size = 2;
        let plane = focused_size * focused_size;

        for y in 0..4 {
            for x in 0..4 {
                let patch = match (y & 1, x & 1) {
                    (0, 0) => 0,
                    (1, 0) => 1,
                    (0, 1) => 2,
                    (1, 1) => 3,
                    _ => unreachable!(),
                };
                let spatial = (y / 2) * focused_size + x / 2;
                for channel in 0..3 {
                    let actual = focused[(patch * 3 + channel) * plane + spatial];
                    let expected = if y < 2 {
                        image.get_pixel(x as u32, y as u32)[channel] as f32
                    } else {
                        114.0
                    };
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
