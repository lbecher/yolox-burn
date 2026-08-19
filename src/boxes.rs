#[derive(Clone, Debug)]
pub struct BoundingBox {
    pub xmin: f32,
    pub ymin: f32,
    pub xmax: f32,
    pub ymax: f32,
    pub confidence: f32,
    pub class_id: usize,
}

const STRIDES: [usize; 3] = [8, 16, 32];

/// Decode and suppress YOLOX predictions with the same rules as yolox-ncnn.
pub fn postprocess(
    output: &[f32],
    num_outputs: usize,
    target_size: usize,
    image_width: u32,
    image_height: u32,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<BoundingBox> {
    let num_classes = num_outputs - 5;
    let scale = target_size as f32 / image_width.max(image_height) as f32;
    let mut proposals = Vec::with_capacity(128);
    let mut anchor = 0;

    for stride in STRIDES {
        let grid = target_size / stride;
        for gy in 0..grid {
            for gx in 0..grid {
                let row = &output[anchor * num_outputs..(anchor + 1) * num_outputs];
                let objectness = row[4];
                anchor += 1;

                // Classification probabilities are in [0, 1]. Most YOLOX anchors
                // can therefore be rejected without decoding boxes or scanning 80 classes.
                if objectness <= score_threshold {
                    continue;
                }
                let class_scores = &row[5..5 + num_classes];
                if !class_scores
                    .iter()
                    .any(|class_score| objectness * class_score > score_threshold)
                {
                    continue;
                }

                let center_x = (row[0] + gx as f32) * stride as f32;
                let center_y = (row[1] + gy as f32) * stride as f32;
                let width = row[2].exp() * stride as f32;
                let height = row[3].exp() * stride as f32;
                let xmin = center_x - width * 0.5;
                let ymin = center_y - height * 0.5;

                for (class_id, class_score) in class_scores.iter().enumerate() {
                    let confidence = objectness * class_score;
                    if confidence > score_threshold {
                        proposals.push(BoundingBox {
                            xmin: (xmin / scale).clamp(0.0, image_width.saturating_sub(1) as f32),
                            ymin: (ymin / scale).clamp(0.0, image_height.saturating_sub(1) as f32),
                            xmax: ((xmin + width) / scale)
                                .clamp(0.0, image_width.saturating_sub(1) as f32),
                            ymax: ((ymin + height) / scale)
                                .clamp(0.0, image_height.saturating_sub(1) as f32),
                            confidence,
                            class_id,
                        });
                    }
                }
            }
        }
    }

    proposals.sort_unstable_by(|a, b| b.confidence.total_cmp(&a.confidence));
    non_maximum_suppression(proposals, iou_threshold)
}

fn non_maximum_suppression(sorted: Vec<BoundingBox>, threshold: f32) -> Vec<BoundingBox> {
    let mut picked: Vec<BoundingBox> = Vec::with_capacity(sorted.len());
    'candidate: for candidate in sorted {
        for previous in &picked {
            if iou(&candidate, previous) > threshold {
                continue 'candidate;
            }
        }
        picked.push(candidate);
    }
    picked
}

fn iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let intersection_width = (a.xmax.min(b.xmax) - a.xmin.max(b.xmin)).max(0.0);
    let intersection_height = (a.ymax.min(b.ymax) - a.ymin.max(b.ymin)).max(0.0);
    let intersection = intersection_width * intersection_height;
    let area_a = (a.xmax - a.xmin).max(0.0) * (a.ymax - a.ymin).max(0.0);
    let area_b = (b.xmax - b.xmin).max(0.0) * (b.ymax - b.ymin).max(0.0);
    intersection / (area_a + area_b - intersection).max(f32::EPSILON)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_overlapping_boxes_across_classes_like_ncnn() {
        let boxes = vec![
            BoundingBox {
                xmin: 0.0,
                ymin: 0.0,
                xmax: 10.0,
                ymax: 10.0,
                confidence: 0.9,
                class_id: 0,
            },
            BoundingBox {
                xmin: 1.0,
                ymin: 1.0,
                xmax: 11.0,
                ymax: 11.0,
                confidence: 0.8,
                class_id: 1,
            },
        ];
        let result = non_maximum_suppression(boxes, 0.45);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].class_id, 0);
    }
}
