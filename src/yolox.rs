use crate::{
    head::{Head, HeadConfig},
    pafpn::{Pafpn, PafpnConfig},
};
use burn::{
    module::Module,
    tensor::{DType, Device, Element, Tensor, backend::Backend},
};
use std::rc::Rc;

use {
    crate::weights::{self, WeightsMeta},
    burn_store::{
        ModuleAdapter, ModuleSnapshot, ModuleStore, PyTorchToBurnAdapter, PytorchStore,
        TensorSnapshot,
    },
};

#[derive(Clone)]
struct F32ToF16Adapter;

impl ModuleAdapter for F32ToF16Adapter {
    fn adapt(&self, snapshot: &TensorSnapshot) -> TensorSnapshot {
        if snapshot.dtype != DType::F32 {
            return snapshot.clone();
        }

        let data_fn = snapshot.clone_data_fn();
        TensorSnapshot::from_closure(
            Rc::new(move || Ok(data_fn()?.convert_dtype(DType::F16))),
            DType::F16,
            snapshot.shape.clone(),
            snapshot.path_stack.clone().unwrap_or_default(),
            snapshot.container_stack.clone().unwrap_or_default(),
            snapshot.tensor_id.unwrap_or_default(),
        )
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// [YOLOX](https://paperswithcode.com/method/yolox) object detection architecture.
#[derive(Module, Debug)]
pub struct Yolox<B: Backend> {
    backbone: Pafpn<B>,
    head: Head<B>,
}

impl<B: Backend> Yolox<B> {
    pub fn forward_focused(&self, x: Tensor<B, 4>) -> Tensor<B, 3> {
        let features = self.backbone.forward_focused(x);
        self.head.forward(features)
    }

    pub fn fuse_for_inference(&mut self) {
        self.backbone.fuse_for_inference();
        self.head.fuse_for_inference();
    }

    /// YOLOX-Nano from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Nano module.
    pub fn yolox_nano(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(0.33, 0.25, num_classes, true).init(device)
    }

    /// YOLOX-Nano from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Nano module with pre-trained weights.
    pub fn yolox_nano_pretrained(
        weights: weights::YoloxNano,
        device: &Device<B>,
    ) -> Result<Self, String> {
        Self::yolox_nano_pretrained_dtype(weights, B::FloatElem::dtype(), device)
    }

    pub fn yolox_nano_pretrained_dtype(
        weights: weights::YoloxNano,
        dtype: DType,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights_dtype(
            Self::yolox_nano(weights.num_classes, device),
            &weights,
            dtype,
        )
    }

    /// YOLOX-Tiny from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Tiny module.
    pub fn yolox_tiny(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(0.33, 0.375, num_classes, false).init(device)
    }

    /// YOLOX-Tiny from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Tiny module with pre-trained weights.
    pub fn yolox_tiny_pretrained(
        weights: weights::YoloxTiny,
        device: &Device<B>,
    ) -> Result<Self, String> {
        Self::yolox_tiny_pretrained_dtype(weights, B::FloatElem::dtype(), device)
    }

    pub fn yolox_tiny_pretrained_dtype(
        weights: weights::YoloxTiny,
        dtype: DType,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights_dtype(
            Self::yolox_tiny(weights.num_classes, device),
            &weights,
            dtype,
        )
    }

    /// YOLOX-S from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-S module.
    pub fn yolox_s(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(0.33, 0.50, num_classes, false).init(device)
    }

    /// YOLOX-S from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-S module with pre-trained weights.
    pub fn yolox_s_pretrained(
        weights: weights::YoloxS,
        device: &Device<B>,
    ) -> Result<Self, String> {
        Self::yolox_s_pretrained_dtype(weights, B::FloatElem::dtype(), device)
    }

    pub fn yolox_s_pretrained_dtype(
        weights: weights::YoloxS,
        dtype: DType,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights_dtype(Self::yolox_s(weights.num_classes, device), &weights, dtype)
    }

    /// YOLOX-M from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-M module.
    pub fn yolox_m(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(0.67, 0.75, num_classes, false).init(device)
    }

    /// YOLOX-M from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-M module with pre-trained weights.
    pub fn yolox_m_pretrained(
        weights: weights::YoloxM,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights(Self::yolox_m(weights.num_classes, device), &weights)
    }

    /// YOLOX-L from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-L module.
    pub fn yolox_l(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(1., 1., num_classes, false).init(device)
    }

    /// YOLOX-L from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-L module with pre-trained weights.
    pub fn yolox_l_pretrained(
        weights: weights::YoloxL,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights(Self::yolox_l(weights.num_classes, device), &weights)
    }

    /// YOLOX-X from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-X module.
    pub fn yolox_x(num_classes: usize, device: &Device<B>) -> Self {
        YoloxConfig::new(1.33, 1.25, num_classes, false).init(device)
    }

    /// YOLOX-X from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430)
    /// with pre-trained weights.
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-X module with pre-trained weights.
    pub fn yolox_x_pretrained(
        weights: weights::YoloxX,
        device: &Device<B>,
    ) -> Result<Self, String> {
        let weights = weights.weights();
        Self::load_weights(Self::yolox_x(weights.num_classes, device), &weights)
    }

    /// Load the original YOLOX PyTorch checkpoint directly into the Rust model.
    fn load_weights(model: Self, weights: &weights::Weights) -> Result<Self, String> {
        Self::load_weights_dtype(model, weights, B::FloatElem::dtype())
    }

    fn load_weights_dtype(
        mut model: Self,
        weights: &weights::Weights,
        dtype: DType,
    ) -> Result<Self, String> {
        let torch_weights = weights
            .download()
            .map_err(|err| format!("Could not download weights: {err}"))?;

        let mut store = PytorchStore::from_file(torch_weights)
            .with_top_level_key("model")
            .with_key_remapping("backbone\\.C3_(.+)", "backbone.c3_$1")
            .with_key_remapping("(backbone\\.backbone\\.dark[2-5])\\.0\\.(.+)", "$1.conv.$2")
            .with_key_remapping("(backbone\\.backbone\\.dark[2-4])\\.1\\.(.+)", "$1.c3.$2")
            .with_key_remapping("(backbone\\.backbone\\.dark5)\\.1\\.(.+)", "$1.spp.$2")
            .with_key_remapping("(backbone\\.backbone\\.dark5)\\.2\\.(.+)", "$1.c3.$2")
            .with_key_remapping(
                "(head\\.(cls|reg)_convs\\.[0-9]+)\\.([0-9]+)\\.(.+)",
                "$1.conv$3.$4",
            );

        let snapshots = store
            .get_all_snapshots()
            .map_err(|err| format!("Could not import PyTorch weights: {err}"))?
            .values()
            .cloned()
            .collect();
        let adapter: Box<dyn ModuleAdapter> = if dtype == DType::F16 {
            Box::new(PyTorchToBurnAdapter.chain(F32ToF16Adapter))
        } else {
            Box::new(PyTorchToBurnAdapter)
        };
        let result = model.apply(snapshots, None, Some(adapter), true);
        if !result.errors.is_empty() || !result.missing.is_empty() {
            return Err(format!("Incomplete YOLOX checkpoint import:\n{result}"));
        }
        model.fuse_for_inference();
        Ok(model)
    }
}

/// [YOLOX detector](Yolox) configuration.
pub struct YoloxConfig {
    backbone: PafpnConfig,
    head: HeadConfig,
}

impl YoloxConfig {
    /// Create a new instance of the YOLOX detector [config](YoloxConfig).
    pub fn new(depth: f64, width: f64, num_classes: usize, depthwise: bool) -> Self {
        let backbone = PafpnConfig::new(depth, width, depthwise);
        let head = HeadConfig::new(num_classes, width, depthwise);

        Self { backbone, head }
    }

    /// Initialize a new [YOLOX detector](Yolox) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> Yolox<B> {
        Yolox {
            backbone: self.backbone.init(device),
            head: self.head.init(device),
        }
    }
}
