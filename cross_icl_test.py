import argparse
import json
import os
import subprocess
import sys
from typing import Optional, Tuple

from offline_utils import apply_offline_env, get_summary_file_path


DEFAULT_MAX_CANDIDATES = 100
DEFAULT_TARGET_POOL_SIZE = 64
DEFAULT_SOURCE_POOL_SIZE_PER_DATASET = 1024
DEFAULT_RL_EPISODES = 40
DEFAULT_REWARD_MODEL_NAME = '/home/hyq/models/llama-3.2-1b'
DEFAULT_EVAL_LABEL_RERANK_TOPN = 1

TARGET_DATASETS = [
    'ARC-Challenge',
    'financial_phrasebank',
    'medmcqa',
    'sciq',
    'social_i_qa',
]


def get_final_summary_path(model_name: str, k: int, target_dataset_name: Optional[str] = None) -> str:
    if target_dataset_name is None:
        return get_summary_file_path(
            exp_name='cross_icl_test_accuracy_reward_final_answer',
            model_name=model_name,
            filename=f'final_results_k={k}.json',
        )
    return get_summary_file_path(
        exp_name='cross_icl_test_accuracy_reward_final_answer',
        dataset_name=target_dataset_name,
        model_name=model_name,
        filename=f'final_results_k={k}.json',
    )


def parse_accuracy_from_stdout(stdout: str) -> Optional[float]:
    marker = '[RESULT] Accuracy = '
    for line in reversed(stdout.splitlines()):
        if marker in line:
            try:
                return float(line.split(marker, 1)[1].strip())
            except Exception:
                return None
    return None


def run_rl_experiment(
    target: str,
    args,
    episodes: int,
    effective_k: int,
) -> Tuple[Optional[float], int]:
    script_path = os.path.join(os.path.dirname(__file__), 'rl_similarity_test.py')
    cmd = [
        sys.executable,
        '-u',
        script_path,
        '--target_dataset_name', target,
        '--model_name', args.m,
        '--reward_model_name', args.reward_model_name,
        '--device', f'cuda:{args.d}',
        '--k', str(effective_k),
        '--rl_episodes', str(episodes),
        '--max_candidates', str(args.max_candidates),
        '--hidden_dim', str(args.hidden_dim),
        '--dropout', str(args.dropout),
        '--update_epochs', str(args.update_epochs),
        '--update_every_episodes', str(args.update_every_episodes),
        '--target_pool_size', str(args.target_pool_size),
        '--source_pool_size_per_dataset', str(args.source_pool_size_per_dataset),
        '--eval_label_rerank_topn', str(args.eval_label_rerank_topn),
        '--deterministic_train_candidate_pool',
    ]
    if args.quiet:
        cmd.append('--quiet')

    print('执行:', ' '.join(cmd))

    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'

    collected_output = []
    process = subprocess.Popen(
        cmd,
        cwd=os.path.dirname(__file__),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=env,
    )

    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end='')
            collected_output.append(line)
    finally:
        return_code = process.wait()

    stdout_text = ''.join(collected_output)
    if return_code != 0:
        return None, return_code

    acc = parse_accuracy_from_stdout(stdout_text)
    return acc, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--target_dataset_name',
        type=str,
        default=None,
        choices=TARGET_DATASETS,
        help='不传时默认顺序运行五个测试集；传入后只运行该测试集',
    )
    parser.add_argument('-k', default=1, type=int)
    parser.add_argument(
        '-m',
        default='meta-llama/Llama-2-7b-hf',
        type=str,
        help='最终评测时调用的命令行模型',
    )
    parser.add_argument(
        '--reward_model_name',
        default=DEFAULT_REWARD_MODEL_NAME,
        type=str,
        help='RL dense reward 与示例选择阶段专用模型，默认 /home/hyq/models/llama-3.2-1b',
    )
    parser.add_argument('-d', default='0', type=str)
    parser.add_argument('-rl_episodes', default=DEFAULT_RL_EPISODES, type=int)
    parser.add_argument(
        '--max_candidates',
        default=DEFAULT_MAX_CANDIDATES,
        type=int,
        help='每一步候选 exemplar 数。默认 100；不要设为 0，0 表示全量候选，速度会非常慢。',
    )
    parser.add_argument('--target_pool_size', default=DEFAULT_TARGET_POOL_SIZE, type=int)
    parser.add_argument('--source_pool_size_per_dataset', default=DEFAULT_SOURCE_POOL_SIZE_PER_DATASET, type=int)
    parser.add_argument('--eval_label_rerank_topn', default=DEFAULT_EVAL_LABEL_RERANK_TOPN, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--update_epochs', default=4, type=int)
    parser.add_argument('--update_every_episodes', default=8, type=int)
    parser.add_argument('--quiet', action='store_true', default=False)
    args = parser.parse_args()

    apply_offline_env(args.d)

    if args.target_dataset_name is None:
        targets = list(TARGET_DATASETS)
        summary_target_name = None
    else:
        targets = [args.target_dataset_name]
        summary_target_name = args.target_dataset_name

    final_results = {}
    for target in targets:
        effective_k = int(args.k)
        effective_episodes = int(args.rl_episodes)

        print(f"\n{'=' * 80}")
        print(
            f'开始任务: target={target}, source_pool=all_compatible_tasks, '
            f'k={effective_k}, rl_episodes={effective_episodes}, '
            f'reward_model={args.reward_model_name}, eval_model={args.m}, '
            f'source_pool_size_per_dataset={args.source_pool_size_per_dataset}, '
            f'target_pool_size={args.target_pool_size}, '
            f'eval_label_rerank_topn={args.eval_label_rerank_topn}'
        )
        print(f"{'=' * 80}")

        acc, code = run_rl_experiment(target, args, effective_episodes, effective_k)
        if code != 0 or acc is None:
            print(f'[失败] target={target}')
            continue

        final_results[target] = float(acc)

    summary_json = get_final_summary_path(args.m, args.k, summary_target_name)
    with open(summary_json, 'w', encoding='utf-8') as handle:
        json.dump(final_results, handle, ensure_ascii=False, indent=2)

    print('\n最终结果:')
    print(json.dumps(final_results, ensure_ascii=False, indent=2))
    print(f'汇总已保存到: {summary_json}')


if __name__ == '__main__':
    main()