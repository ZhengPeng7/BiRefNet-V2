import os
import argparse
from glob import glob
import prettytable as pt

from metrics import evaluator, sort_and_round_scores
from configs.config import config


def do_eval(args):
    os.makedirs(args.save_dir, exist_ok=True)
    task_to_field_names = {
        'DIS5K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'COD': ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", 'MAE', "maxFm", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
        'HRSOD': ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MAE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
        'General': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'Matting': ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", 'MSE', "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
        'General-2K': ["Dataset", "Method", "maxFm", "wFmeasure", 'MAE', "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", 'mBA', 'maxBIoU', 'meanBIoU'],
        'Others': ["Dataset", "Method", "Smeasure", 'MAE', "maxEm", "meanEm", "maxFm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", 'mBA', 'maxBIoU', 'meanBIoU'],
    }
    for data_name in args.data_lst.split('+'):
        print('#' * 20, data_name, '#' * 20)
        if not glob(os.path.join(args.pred_root, args.model_lst[0], data_name)):
            print(f'Skip dataset {data_name}.')
            continue
        gt_paths = sorted(glob(os.path.join(args.gt_root, data_name, 'gt', '*')))

        tb = pt.PrettyTable()
        tb.vertical_char = '&'
        tb.field_names = task_to_field_names.get(config.task, task_to_field_names['Others'])
        tb.min_width["Method"] = max(max((len(m) for m in args.model_lst), default=40), 40)
        for model_name in args.model_lst:
            print(f'\tEvaluating model: {model_name}...')
            pred_paths = [p.replace(args.gt_root, os.path.join(args.pred_root, model_name)).replace('/gt/', '/') for p in gt_paths]

            em, sm, fm, mae, mse, wfm, hce, mba, biou = evaluator(
                gt_paths=gt_paths,
                pred_paths=pred_paths,
                metrics=args.metrics.split('+'),
                verbose=config.verbose_eval,
                num_workers=8,
            )
            scores = sort_and_round_scores(config.task, [em, sm, fm, mae, mse, wfm, hce, mba, biou])
            scores = [
                '.' + format(s, '.3f').split('.')[-1] if s <= 1 else format(s, '<4')
                for s in scores
            ]
            records = [data_name, model_name] + scores
            tb.add_row(records)
            with open(os.path.join(args.save_dir, f'{data_name}_eval.log'), 'w+') as file_to_write:
                file_to_write.write(str(tb) + '\n')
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
        all_metrics = ['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'HCE']
        has_dis = any('DIS-' in d for d in args.data_lst.split('+'))
        args.metrics = '+'.join(all_metrics if has_dis else all_metrics[:-1])

    def sort_key(model_name):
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

    try:
        all_methods = sorted(
            [m for m in os.listdir(args.pred_root) if 'epoch_' in m],
            key=sort_key
        )
    except Exception as e:
        print(f"Exception: {type(e).__name__} at line {e.__traceback__.tb_lineno} of {__file__}: {e}")
        all_methods = sorted(os.listdir(args.pred_root))

    if args.ckpt_folder:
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
