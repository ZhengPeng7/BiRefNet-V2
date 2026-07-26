"""
Generate multi-granularity language descriptions for DIS5K images using Qwen3-VL.

Input: original images + GT masks (two images fed to VLM)
Output: JSON file with per-image prompt lists at 4 granularity levels:
    prompts[0]: Default — category + appearance + scene context (10-18 words, aligned with LawDIS style)
    prompts[1]: Minimal — object category only (2-5 words)
    prompts[2]: Brief — category + brief appearance (5-10 words)
    prompts[3]: Detailed — full description with shape, color, texture, scene (20-35 words)

Usage:
    python tools/generate_descriptions.py \
        --data_root <DATASET_ROOT>/DIS5K \
        --split DIS-TR \
        --output_dir <SERIES_ROOT>/references/DIS5K_descriptions \
        --model_id Qwen/Qwen3-VL-8B-Instruct \
        --max_pixels 802816
"""

import argparse
import json
import os
import glob
from pathlib import Path

# Descriptions are project-level material (they describe the dataset, not the model),
# so they land in <series>/references/. Derived from __file__ — never hardcode a root.
_SERIES_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUT = _SERIES_ROOT / 'references' / 'DIS5K_descriptions'
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor


INSTRUCTION_TEMPLATE = """\
The first image is a photograph. The second image is its ground-truth segmentation mask \
(white = target object, black = background).

Please describe the target object (the white region in the mask) at four levels of detail. \
Include the object's appearance AND relevant scene context at each level.

Return EXACTLY four lines, one per level, with no extra text or numbering:
- Line 1: Category + appearance + scene context (10-18 words, similar to typical image captions)
- Line 2: Object category only (2-5 words)
- Line 3: Category + brief appearance (5-10 words)
- Line 4: Detailed description with shape, color, texture, and full scene context (20-35 words)"""


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True,
                        help='Root dir of the dataset, e.g. <DATASET_ROOT>/DIS5K')
    parser.add_argument('--split', type=str, default='DIS-TR',
                        help='Dataset split: DIS-TR, DIS-VD, DIS-TE1, ...')
    parser.add_argument('--output_dir', type=str, default=str(_DEFAULT_OUT),
                        help='default: <series-root>/references/DIS5K_descriptions')
    parser.add_argument('--model_id', type=str, default='Qwen/Qwen3-VL-8B-Instruct')
    parser.add_argument('--max_pixels', type=int, default=802816,
                        help='Max pixels per image for processor (default: 1024*28*28)')
    parser.add_argument('--min_pixels', type=int, default=200704,
                        help='Min pixels per image for processor (default: 256*28*28)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from existing output file, skip already processed images')
    parser.add_argument('--dry_run', action='store_true',
                        help='Dry run: only process first 3 images, no model loading')
    return parser.parse_args()


def collect_image_paths(data_root, split):
    im_dir = os.path.join(data_root, split, 'im')
    gt_dir = os.path.join(data_root, split, 'gt')
    im_paths = sorted(glob.glob(os.path.join(im_dir, '*')))
    samples = []
    for im_path in im_paths:
        basename = os.path.splitext(os.path.basename(im_path))[0]
        gt_path = os.path.join(gt_dir, basename + '.png')
        if not os.path.exists(gt_path):
            print(f'Warning: GT mask not found for {im_path}, skipping.')
            continue
        img_key = f'{split}/im/{os.path.basename(im_path)}'
        samples.append({'img_key': img_key, 'im_path': im_path, 'gt_path': gt_path})
    return samples


def parse_response(response_text):
    """Parse VLM response into 4 granularity levels."""
    lines = [line.strip() for line in response_text.strip().split('\n') if line.strip()]
    cleaned = []
    for line in lines:
        for prefix in ['1.', '2.', '3.', '4.', '-', 'L1:', 'L2:', 'L3:', 'L4:',
                        'Line 1:', 'Line 2:', 'Line 3:', 'Line 4:']:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        if line:
            cleaned.append(line)

    if len(cleaned) >= 4:
        return cleaned[:4]
    elif len(cleaned) > 0:
        while len(cleaned) < 4:
            cleaned.append(cleaned[-1])
        return cleaned[:4]
    else:
        return None


def load_model(model_id, max_pixels, min_pixels):
    print(f'Loading model: {model_id}')
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map='auto',
        attn_implementation='sdpa',
    )
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    model.eval()
    print('Model loaded.')
    return model, processor


def generate_description(model, processor, im_path, gt_path):
    original_image = Image.open(im_path).convert('RGB')
    gt_mask = Image.open(gt_path).convert('RGB')

    messages = [
        {
            'role': 'user',
            'content': [
                {'type': 'image', 'image': original_image},
                {'type': 'image', 'image': gt_mask},
                {'type': 'text', 'text': INSTRUCTION_TEMPLATE},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors='pt',
    )
    inputs.pop('token_type_ids', None)
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return response


def main():
    args = parse_args()

    samples = collect_image_paths(args.data_root, args.split)
    print(f'Found {len(samples)} images in {args.split}.')

    if args.dry_run:
        samples = samples[:3]
        print(f'Dry run: processing only {len(samples)} images.')

    output_path = os.path.join(args.output_dir, f'{args.split}.json')
    existing = {}
    if args.resume and os.path.exists(output_path):
        with open(output_path, 'r') as f:
            for entry in json.load(f):
                existing[entry['img']] = entry
        print(f'Resuming: {len(existing)} images already processed.')

    if not args.dry_run:
        model, processor = load_model(args.model_id, args.max_pixels, args.min_pixels)

    # All completed entries live in `merged` from the start, so every (periodic or
    # final) save rewrites the FULL completed set — the old append-as-reached list
    # lost later-ordered completed entries when a resumed run crashed mid-way.
    merged = dict(existing)

    def _save() -> int:
        os.makedirs(args.output_dir, exist_ok=True)
        ordered = [merged[s['img_key']] for s in samples if s['img_key'] in merged]
        with open(output_path, 'w') as f:
            json.dump(ordered, f, indent=2, ensure_ascii=False)
        return len(ordered)

    failed = []
    n_new = 0
    for sample in tqdm(samples, desc=f'Generating descriptions for {args.split}'):
        img_key = sample['img_key']

        if img_key in merged:
            continue

        if args.dry_run:
            merged[img_key] = {
                'img': img_key,
                'prompts': [
                    'DRY_RUN: default (category+appearance+scene, ~15 words)',
                    'DRY_RUN: minimal (category only, ~3 words)',
                    'DRY_RUN: brief (category+appearance, ~7 words)',
                    'DRY_RUN: detailed (full description, ~25 words)',
                ],
            }
            continue

        try:
            response = generate_description(model, processor, sample['im_path'], sample['gt_path'])
            prompts = parse_response(response)
            if prompts is None:
                print(f'\nFailed to parse response for {img_key}: {response[:100]}')
                failed.append({'img': img_key, 'raw_response': response})
                continue
            merged[img_key] = {
                'img': img_key,
                'prompts': prompts,
            }
        except Exception as e:
            print(f'\nError processing {img_key}: {e}')
            failed.append({'img': img_key, 'error': str(e)})
            continue

        # Periodic save every 100 newly generated images
        n_new += 1
        if n_new % 100 == 0:
            _save()

    n_saved = _save()
    print(f'\nSaved {n_saved} descriptions to {output_path}')

    if failed:
        failed_path = os.path.join(args.output_dir, f'{args.split}_failed.json')
        with open(failed_path, 'w') as f:
            json.dump(failed, f, indent=2, ensure_ascii=False)
        print(f'Saved {len(failed)} failures to {failed_path}')


if __name__ == '__main__':
    main()
