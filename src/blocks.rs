use burn::{
    config::Config,
    module::{Module, Param},
    nn::{
        BatchNorm, BatchNormConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Tensor, activation::silu, backend::Backend},
};

/// Compute the number of channels based on the provided factor.
pub fn expand(num_channels: usize, factor: f64) -> usize {
    (num_channels as f64 * factor).floor() as usize
}

/// A base convolution block.
/// Allows to switch between regular and depthwise separable convolution blocks based on the
/// architecture.
#[derive(Module, Debug)]
pub enum Conv<B: Backend> {
    /// Basic convolution block used for all variants.
    BaseConv(BaseConv<B>),
    /// Depthwise separable convolution block, used for some blocks by YOLOX-Nano.
    DwsConv(DwsConv<B>),
}

impl<B: Backend> Conv<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        match self {
            Self::BaseConv(conv) => conv.forward(x),
            Self::DwsConv(conv) => conv.forward(x),
        }
    }

    pub fn fuse_for_inference(&mut self) {
        match self {
            Self::BaseConv(conv) => conv.fuse_for_inference(),
            Self::DwsConv(conv) => conv.fuse_for_inference(),
        }
    }
}

#[derive(Config, Debug)]
pub struct ConvConfig {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    depthwise: bool,
}

impl ConvConfig {
    /// Initialize a new [convolution block](Conv) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> Conv<B> {
        if self.depthwise {
            Conv::DwsConv(
                DwsConvConfig::new(
                    self.in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                )
                .init(device),
            )
        } else {
            Conv::BaseConv(
                BaseConvConfig::new(
                    self.in_channels,
                    self.out_channels,
                    self.kernel_size,
                    self.stride,
                    1,
                )
                .init(device),
            )
        }
    }
}

/// A Conv2d -> BatchNorm -> activation block.
#[derive(Module, Debug)]
pub struct BaseConv<B: Backend> {
    conv: Conv2d<B>,
    bn: BatchNorm<B>,
    fused: bool,
}

impl<B: Backend> BaseConv<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.conv.forward(x);
        let x = if self.fused { x } else { self.bn.forward(x) };

        silu(x)
    }

    /// Fold BatchNorm into Conv2d for inference, removing one kernel dispatch.
    pub fn fuse_for_inference(&mut self) {
        if self.fused {
            return;
        }

        let device = self.conv.weight.device();
        let dtype = self.conv.weight.val().dtype();
        let [out_channels, _, _, _] = self.conv.weight.shape().dims();
        let scale =
            self.bn.gamma.val() / (self.bn.running_var.value_sync() + self.bn.epsilon).sqrt();
        let conv_bias = self
            .conv
            .bias
            .as_ref()
            .map(Param::val)
            .unwrap_or_else(|| Tensor::zeros([out_channels], (&device, dtype)));

        let weight = self.conv.weight.val() * scale.clone().reshape([out_channels, 1, 1, 1]);
        let bias = self.bn.beta.val() + (conv_bias - self.bn.running_mean.value_sync()) * scale;

        self.conv.weight = Param::from_tensor(weight);
        self.conv.bias = Some(Param::from_tensor(bias));
        self.fused = true;
    }
}

/// [Base convolution block](BaseConv) configuration.
pub struct BaseConvConfig {
    conv: Conv2dConfig,
    bn: BatchNormConfig,
}

impl BaseConvConfig {
    /// Create a new instance of the base convolution block [config](BaseConvConfig).
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        groups: usize,
    ) -> Self {
        // Same padding
        let pad = (kernel_size - 1) / 2;

        let conv = Conv2dConfig::new([in_channels, out_channels], [kernel_size, kernel_size])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
            .with_groups(groups)
            .with_bias(false);
        let bn = BatchNormConfig::new(out_channels)
            .with_epsilon(1e-3)
            .with_momentum(0.03);

        Self { conv, bn }
    }

    /// Initialize a new [base convolution block](BaseConv) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> BaseConv<B> {
        BaseConv {
            conv: self.conv.init(device),
            bn: self.bn.init(device),
            fused: false,
        }
    }
}

/// A [depthwise separable convolution](https://paperswithcode.com/method/depthwise-separable-convolution)
/// block. Both depthwise and pointwise blocks consist of a Conv2d -> BatchNorm -> activation block.
#[derive(Module, Debug)]
pub struct DwsConv<B: Backend> {
    dconv: BaseConv<B>,
    pconv: BaseConv<B>,
}

impl<B: Backend> DwsConv<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.dconv.forward(x);
        self.pconv.forward(x)
    }

    pub fn fuse_for_inference(&mut self) {
        self.dconv.fuse_for_inference();
        self.pconv.fuse_for_inference();
    }
}

/// [Depthwise separable convolution block](DwsConv) configuration.
pub struct DwsConvConfig {
    dconv: BaseConvConfig,
    pconv: BaseConvConfig,
}

impl DwsConvConfig {
    /// Create a new instance of the depthwise separable convolution block [config](DwsConvConfig).
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, stride: usize) -> Self {
        // Depthwise conv
        let dconv = BaseConvConfig::new(in_channels, in_channels, kernel_size, stride, in_channels);
        // Pointwise conv
        let pconv = BaseConvConfig::new(in_channels, out_channels, 1, 1, 1);

        Self { dconv, pconv }
    }

    /// Initialize a new [depthwise separable convolution block](DwsConv) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> DwsConv<B> {
        DwsConv {
            dconv: self.dconv.init(device),
            pconv: self.pconv.init(device),
        }
    }
}

/// Focus width and height information into channel space.
#[derive(Module, Debug)]
pub struct Focus<B: Backend> {
    conv: BaseConv<B>,
}

impl<B: Backend> Focus<B> {
    /// Forward an input that was already rearranged by the CPU preprocessor.
    pub fn forward_focused(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        self.conv.forward(x)
    }

    pub fn fuse_for_inference(&mut self) {
        self.conv.fuse_for_inference();
    }
}

/// [Focus block](Focus) configuration.
pub struct FocusConfig {
    conv: BaseConvConfig,
}

impl FocusConfig {
    /// Create a new instance of the focus block [config](FocusConfig).
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, stride: usize) -> Self {
        let conv = BaseConvConfig::new(in_channels * 4, out_channels, kernel_size, stride, 1);

        Self { conv }
    }

    /// Initialize a new [focus block](Focus) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> Focus<B> {
        Focus {
            conv: self.conv.init(device),
        }
    }
}

/// Dual convolution block used for feature extraction in the prediction head.
#[derive(Module, Debug)]
pub struct ConvBlock<B: Backend> {
    conv0: Conv<B>,
    conv1: Conv<B>,
}

impl<B: Backend> ConvBlock<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.conv0.forward(x);
        self.conv1.forward(x)
    }

    pub fn fuse_for_inference(&mut self) {
        self.conv0.fuse_for_inference();
        self.conv1.fuse_for_inference();
    }
}

/// [Dual convolution block](ConvBlock) configuration.
pub struct ConvBlockConfig {
    conv0: ConvConfig,
    conv1: ConvConfig,
}

impl ConvBlockConfig {
    /// Create a new instance of the dual convolution block [config](ConvBlockConfig).
    pub fn new(channels: usize, kernel_size: usize, stride: usize, depthwise: bool) -> Self {
        let conv0 = ConvConfig::new(channels, channels, kernel_size, stride, depthwise);
        let conv1 = ConvConfig::new(channels, channels, kernel_size, stride, depthwise);

        Self { conv0, conv1 }
    }

    /// Initialize a new [dual convolution block](ConvBlock) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> ConvBlock<B> {
        ConvBlock {
            conv0: self.conv0.init(device),
            conv1: self.conv1.init(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{backend::NdArray, tensor::Tolerance};

    #[test]
    fn batch_norm_folding_preserves_output() {
        let device = Default::default();
        let mut block = BaseConvConfig::new(3, 8, 3, 1, 1).init::<NdArray>(&device);
        let input = Tensor::<NdArray, 4>::ones([1, 3, 16, 16], &device);

        let expected = block.forward(input.clone()).into_data();
        block.fuse_for_inference();
        let actual = block.forward(input).into_data();

        actual.assert_approx_eq::<f32>(&expected, Tolerance::absolute(1e-5));
    }
}
