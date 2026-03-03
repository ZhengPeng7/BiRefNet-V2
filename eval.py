import os
import argparse
from glob import glob
import prettytable as pt

from metrics import evaluator, sort_and_round_scores
from configs.config import config


def _load_existing_rows(log_path, field_names):
    """Parse existing PrettyTable log to recover previously stored rows (keyed by method name)."""
    existing = {}
    if not os.path.exists(log_path):
        return existing
    try:
        n = len(field_names)
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line.startswith('&'):
                    continue
                parts = [p.strip() for p in line.split('&') if p.strip()]
                if len(parts) != n:
                    continue
                if parts[0] == 'Dataset' and parts[1] == 'Method':
                    # Validate schema: header must match expected field_names
                    if parts != field_names:
                        return {}
                    continue
                existing[parts[1]] = parts  # key by Method name
    except Exception:
        pass
    return existing


def _sort_key(model_name):
    for separator in ('--epoch_', 'epoch_'):
        parts = model_name.split(separator)
        if len(parts) == 2:
            method_name = parts[0].rstrip('-_')
            try:
                epoch_num = int(parts[1].split('-')[0])
            except ValueError:
                epoch_num = 0
            return (method_name, -epoch_num)
    return (model_name, 0)


def do_eval(args):
    os.makedirs(args.save_dir, exist_ok=True)
    task_to_field_names = {
        'DIS5K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'COD': ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", 'MAE', "maxFm", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
        'HRSOD': ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MAE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
        'General': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'Matting': ["Dataset", "Method", "SAD", "MSE", "MAD", "SAD-T", "MSE-T", "MAD-T", "GRAD", "CONN",
                    "Smeasure", "maxFm", "meanFm", "adpFm"],
        'General-2K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'PolypSeg': ["Dataset", "Method", "meanDice", "meanIoU", "wFmeasure", "Smeasure", "maxEm", 'MAE', "maxFm", "meanFm", "meanEm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'Others': ["Dataset", "Method", "Smeasure", 'MAE', "maxEm", "meanEm", "maxFm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
    }
    for data_name in args.data_lst.split('+'):
        print('#' * 20, data_name, '#' * 20)
        if not glob(os.path.join(args.pred_root, args.model_lst[0], data_name)):
            print(f'Skip dataset {data_name}.')
            continue
        gt_paths = sorted(glob(os.path.join(args.gt_root, data_name, 'gt', '*')))

        field_names = task_to_field_names.get(config.task, task_to_field_names['Others'])
        log_path = os.path.join(args.save_dir, f'{data_name}_eval.log')

        # Load previously stored rows from existing log file
        all_rows = _load_existing_rows(log_path, field_names)  # method_name -> row_list

        for model_name in args.model_lst:
            print(f'\tEvaluating model: {model_name}...')
            pred_paths = [p.replace(args.gt_root, os.path.join(args.pred_root, model_name)).replace('/gt/', '/') for p in gt_paths]

            results = evaluator(
                gt_paths=gt_paths,
                pred_paths=pred_paths,
                metrics=args.metrics.split('+'),
                verbose=config.verbose_eval,
                num_workers=8,
            )
            scores = sort_and_round_scores(config.task, results)
            def _fmt_score(s):
                if s > 1:
                    return format(s, '<4')
                if s < 0.01 and s >= 0:
                    return '.' + format(s, '.5f').split('.')[-1]
                return '.' + format(s, '.3f').split('.')[-1]
            scores = [_fmt_score(s) for s in scores]
            all_rows[model_name] = [data_name, model_name] + scores

        # Rebuild PrettyTable from all accumulated rows and write log
        tb = pt.PrettyTable()
        tb.vertical_char = '&'
        tb.field_names = field_names
        tb.min_width["Method"] = max(max((len(m) for m in all_rows.keys()), default=40), 40)
        for model_name in sorted(all_rows.keys(), key=_sort_key):
            tb.add_row(all_rows[model_name])
        with open(log_path, 'w') as f:
            f.write(str(tb) + '\n')
        print(tb)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_root', type=str, help='ground-truth root', default=os.path.join(config.data_root_dir, config.task))
    parser.add_argument('--pred_root', type=str, help='prediction root', default='./e_preds')
    parser.add_argument('--data_lst', type=str, help='test datasets', default=config.testsets.replace(',', '+'))
    parser.add_argument('--save_dir', type=str, help='directory to save results', default='e_results')
    parser.add_argument('--metrics', type=str, help='candidate competitors', default='+'.join(['S', 'MAE']))
    parser.add_argument('--ckpt_folder', type=str, default=None, help='Only evaluate methods from this ckpt folder (matches inference.py --ckpt_folder)')
    args = parser.parse_args()

    if args.metrics == 'all':
        all_metrics = ['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'Dice', 'IoU',
                       'SAD', 'MAD', 'SAD_T', 'MSE_T', 'MAD_T', 'GRAD', 'CONN']
        has_dis = any('DIS-' in d for d in args.data_lst.split('+'))
        if has_dis:
            all_metrics.append('HCE')
        if config.task == 'Matting':
            all_metrics[all_metrics.index('MSE')] = 'mMSE'
        args.metrics = '+'.join(all_metrics)

    try:
        all_methods = sorted(
            [m for m in os.listdir(args.pred_root) if 'epoch_' in m],
            key=_sort_key
        )
    except Exception as e:
        print(f"Exception: {type(e).__name__} at line {e.__traceback__.tb_lineno} of {__file__}: {e}")
        all_methods = sorted(os.listdir(args.pred_root))

    if args.ckpt_folder and args.ckpt_folder.lower() != 'all':
        # Derive expected method names using the same logic as inference.py
        ckpt_files = sorted(glob(os.path.join(args.ckpt_folder, '*.pth')))
        expected_prefixes = set()
        for w in ckpt_files:
            parts = w.split(os.sep)[-2:]
            method = '--'.join(p.removesuffix('.pth') for p in parts)
            expected_prefixes.add(method)
        args.model_lst = [m for m in all_methods if any(m == ep or m.startswith(ep + '-') for ep in expected_prefixes)]
        if not args.model_lst:
            print(f'Warning: no matching predictions found in {args.pred_root} for ckpt_folder {args.ckpt_folder}')
            print(f'  Expected methods: {sorted(expected_prefixes)}')
            print(f'  Available methods: {all_methods}')
            exit(1)
    else:
        args.model_lst = all_methods

    do_eval(args)
