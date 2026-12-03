# SPDX-License-Identifier: Apache-2.0
"""Flash-Next Qwen vision tower on the shared Hibana image interface.

Prototype: the weight layout matches the Transformers Qwen3.5 vision module.
Decoder M-RoPE integration is required before this can be enabled in a server.
"""
from __future__ import annotations
import json
import os
import torch
from PIL import Image
from transformers import Qwen2VLImageProcessorPil
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5VisionModel

PATCH=16
MERGE=2
MIN_PIXELS=256*256
DEFAULT_MAX_PIXELS=2048*2048
CHECKPOINT_MAX_PIXELS=4096*4096
IMAGE_TOKEN=248056
IMAGE_START=248053
IMAGE_END=248054

class QwenVision:
    image_token, image_start, image_end = IMAGE_TOKEN, IMAGE_START, IMAGE_END
    template_markers = True
    uses_mrope = True

    def __init__(self, weights, snap, device):
        self.max_pixels = int(os.environ.get('HIBANA_VISION_MAX_PIXELS', DEFAULT_MAX_PIXELS))
        if not MIN_PIXELS <= self.max_pixels <= CHECKPOINT_MAX_PIXELS:
            raise ValueError(f'HIBANA_VISION_MAX_PIXELS must be {MIN_PIXELS} to {CHECKPOINT_MAX_PIXELS}')
        self.identity = f'qwen4-exp-vision:v1:patch16:merge2:pil-bicubic:{MIN_PIXELS}-{self.max_pixels}\n'.encode('ascii')
        # Keep the 1 GiB baseline and budget 3 GiB at 4 MiPx, scaling for larger caps.
        self.workspace_bytes = max(1 << 30, 768 * self.max_pixels)
        self.device = torch.device(device)
        config=json.loads((snap / 'config.json').read_text())['vision_config']
        config.pop('model_type',None)
        config.pop('deepstack_visual_indexes',None)
        with torch.device('meta'):
            self.tower=Qwen3_5VisionModel(Qwen3_5VisionConfig(**config))
        state={name:weights.get('model.visual.'+name).to(self.device) for name in self.tower.state_dict()}
        self.tower.load_state_dict(state,assign=True)
        r=self.tower.rotary_pos_emb
        r.inv_freq=1.0/(r.theta ** (torch.arange(0,r.dim,2,dtype=torch.float32,device=self.device)/r.dim))
        self.tower.eval()
        self.processor=Qwen2VLImageProcessorPil(patch_size=PATCH,temporal_patch_size=2,merge_size=MERGE,
                   size={'shortest_edge':MIN_PIXELS,'longest_edge':self.max_pixels},
                   image_mean=[0.5]*3,image_std=[0.5]*3)

    @property
    def bytes(self):
        return sum(p.numel()*p.element_size() for p in self.tower.parameters())

    def grid(self,width,height):
        h,w=smart_resize(height,width,factor=PATCH*MERGE,min_pixels=MIN_PIXELS,max_pixels=self.max_pixels)
        return 1,h//PATCH,w//PATCH

    def tokens(self,width,height):
        _,h,w=self.grid(width,height)
        return (h//MERGE)*(w//MERGE)

    def preprocess(self,rgb):
        result=self.processor(images=Image.fromarray(rgb),return_tensors='pt')
        return result['pixel_values'],result['image_grid_thw']

    @torch.inference_mode()
    def encode(self,pixels):
        values,grid=pixels
        return self.tower(values.to(self.device,dtype=torch.bfloat16),grid_thw=grid.to(self.device)).pooler_output
