use crate::{
    blocks::{BaseConv, BaseConvConfig, ConvBlock, ConvBlockConfig, expand},
    pafpn::FpnFeatures,
};
use burn::{
    module::Module,
    nn::{
        Initializer, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Device, Tensor, activation::sigmoid, backend::Backend},
};
use itertools::{izip, multiunzip};

const IN_CHANNELS: [usize; 3] = [256, 512, 1024];
const PRIOR_PROB: f64 = 1e-2;

/// YOLOX head.
#[derive(Module, Debug)]
pub struct Head<B: Backend> {
    stems: Vec<BaseConv<B>>,
    cls_convs: Vec<ConvBlock<B>>,
    reg_convs: Vec<ConvBlock<B>>,
    cls_preds: Vec<Conv2d<B>>,
    reg_preds: Vec<Conv2d<B>>,
    obj_preds: Vec<Conv2d<B>>,
}

impl<B: Backend> Head<B> {
    pub fn forward(&self, x: FpnFeatures<B>) -> Tensor<B, 3> {
        let features: [Tensor<B, 4>; 3] = [x.0, x.1, x.2];

        // Outputs for each feature map
        let outputs: Vec<Tensor<B, 3>> = izip!(
            features,
            &self.stems,
            &self.cls_convs,
            &self.cls_preds,
            &self.reg_convs,
            &self.reg_preds,
            &self.obj_preds
        )
        .map(
            |(feat, stem, cls_conv, cls_pred, reg_conv, reg_pred, obj_pred)| {
                let feat = stem.forward(feat);

                let cls_feat = cls_conv.forward(feat.clone());
                let cls_out = cls_pred.forward(cls_feat);

                let reg_feat = reg_conv.forward(feat);
                let reg_out = reg_pred.forward(reg_feat.clone());

                let obj_out = obj_pred.forward(reg_feat);

                // Output [B, 5 + num_classes, num_anchors]
                let out = Tensor::cat(vec![reg_out, sigmoid(obj_out), sigmoid(cls_out)], 1);
                out.flatten(2, 3)
            },
        )
        .collect();

        // Decode on the CPU after one device-to-host copy. This avoids building
        // grid tensors and dispatching several tiny kernels for every image.
        Tensor::cat(outputs, 2).swap_dims(2, 1)
    }

    pub fn fuse_for_inference(&mut self) {
        for stem in &mut self.stems {
            stem.fuse_for_inference();
        }
        for conv in &mut self.cls_convs {
            conv.fuse_for_inference();
        }
        for conv in &mut self.reg_convs {
            conv.fuse_for_inference();
        }
    }
}

/// [YOLOX head](Head) configuration.
pub struct HeadConfig {
    stems: Vec<BaseConvConfig>,
    cls_convs: Vec<ConvBlockConfig>,
    reg_convs: Vec<ConvBlockConfig>,
    cls_preds: Vec<Conv2dConfig>,
    reg_preds: Vec<Conv2dConfig>,
    obj_preds: Vec<Conv2dConfig>,
}

impl HeadConfig {
    /// Create a new instance of the YOLOX head [config](HeadConfig).
    pub fn new(num_classes: usize, width: f64, depthwise: bool) -> Self {
        let hidden_channels: usize = 256;
        // Initialize conv2d biases for classification and objectness heads
        let bias = -f64::ln((1.0 - PRIOR_PROB) / PRIOR_PROB);

        let (stems, cls_convs, reg_convs, cls_preds, reg_preds, obj_preds) =
            multiunzip(IN_CHANNELS.into_iter().map(|in_channels| {
                let stem = BaseConvConfig::new(
                    expand(in_channels, width),
                    expand(hidden_channels, width),
                    1,
                    1,
                    1,
                );

                let cls_conv =
                    ConvBlockConfig::new(expand(hidden_channels, width), 3, 1, depthwise);
                let reg_conv =
                    ConvBlockConfig::new(expand(hidden_channels, width), 3, 1, depthwise);

                let cls_pred =
                    Conv2dConfig::new([expand(hidden_channels, width), num_classes], [1, 1])
                        .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0))
                        .with_initializer(Initializer::Constant { value: bias });
                let reg_pred = Conv2dConfig::new([expand(hidden_channels, width), 4], [1, 1])
                    .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0));
                let obj_pred = Conv2dConfig::new([expand(hidden_channels, width), 1], [1, 1])
                    .with_padding(PaddingConfig2d::Explicit(0, 0, 0, 0))
                    .with_initializer(Initializer::Constant { value: bias });

                (stem, cls_conv, reg_conv, cls_pred, reg_pred, obj_pred)
            }));

        Self {
            stems,
            cls_convs,
            reg_convs,
            cls_preds,
            reg_preds,
            obj_preds,
        }
    }

    /// Initialize a new [YOLOX head](Head) module.
    pub fn init<B: Backend>(&self, device: &Device<B>) -> Head<B> {
        Head {
            stems: self.stems.iter().map(|m| m.init(device)).collect(),
            cls_convs: self.cls_convs.iter().map(|m| m.init(device)).collect(),
            reg_convs: self.reg_convs.iter().map(|m| m.init(device)).collect(),
            cls_preds: self.cls_preds.iter().map(|m| m.init(device)).collect(),
            reg_preds: self.reg_preds.iter().map(|m| m.init(device)).collect(),
            obj_preds: self.obj_preds.iter().map(|m| m.init(device)).collect(),
        }
    }
}
