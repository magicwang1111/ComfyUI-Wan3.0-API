"""Small paid HappyWan provider probes; persist task IDs and resume queries safely."""
import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType('wan_bailian_smoke')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
config = importlib.import_module(package.__name__ + '.config')
bailian = importlib.import_module(package.__name__ + '.bailian')
happywan = importlib.import_module(package.__name__ + '.happywan')
opc = importlib.import_module(package.__name__ + '.opc')


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', required=True, type=Path)
    parser.add_argument('--provider', choices=('bailian', 'opc'), default='bailian')
    parser.add_argument('--models', nargs='+', default=['happywan', 'happywan-prime'])
    parser.add_argument('--confirm-paid', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not args.resume and not args.confirm_paid:
        parser.error('Generation requires --confirm-paid; --resume only queries recorded task IDs')
    if args.state.exists() and not args.resume:
        parser.error('State already exists; use --resume, never resubmit an uncertain task')
    settings = config.load_bailian_config() if args.provider == 'bailian' else config.load_opc_config()
    state = json.loads(args.state.read_text(encoding='utf-8')) if args.resume else {
        'provider': args.provider, 'endpoint': settings.base_url, 'resolution': '480P', 'duration': 2,
        'audio': False, 'models': {name: {} for name in args.models}}
    if state['endpoint'] != settings.base_url:
        parser.error('Configured endpoint changed; query tasks at the original endpoint')
    client_type = happywan.HappyWanClient if args.provider == 'bailian' else opc.OpcClient
    with client_type(settings) as client:
        if not args.resume:
            for name, entry in state['models'].items():
                entry.update(phase='submission_started', started_at=time.time())
                save(args.state, state)
                request = happywan.HappyWanRequest('A calm lake reflecting morning light, gentle ripples, static camera.',
                    '480P', '16:9', 2, 'happywan-model-check', audio=False,
                    model='happywan-prime' if 'happywan-prime' in name else 'happywan')
                payload = happywan.build_payload(request)
                payload['model'] = name
                try:
                    submission = client.submit_payload(payload)
                except bailian.BailianSubmissionUncertain as exc:
                    entry.update(phase='submission_unknown', error=str(exc))
                except bailian.BailianError as exc:
                    entry.update(phase='rejected', error=str(exc))
                else:
                    entry.update(phase='submitted', task_id=submission.task_id, request_id=submission.request_id)
                save(args.state, state)
                print(json.dumps({'model': name, **entry}), flush=True)
        deadline = time.monotonic() + settings.max_wait_seconds
        while time.monotonic() < deadline:
            pending = False
            for name, entry in state['models'].items():
                if not entry.get('task_id') or entry.get('status') in ('SUCCEEDED', 'FAILED', 'CANCELED', 'CANCELLED', 'ERROR'):
                    continue
                pending = True
                try:
                    detail = client.describe_task(entry['task_id'])
                    status = client.check_task(detail, entry['task_id'])
                except bailian.BailianTaskError as exc:
                    entry.update(status='FAILED' if exc.terminal else 'QUERY_ERROR', error=str(exc))
                except bailian.BailianError as exc:
                    entry.update(status='QUERY_ERROR', error=str(exc))
                else:
                    entry['status'] = status
                    if status == 'SUCCEEDED':
                        output = detail.get('output', {})
                        # Persist the result URL locally for validation, never print it.
                        entry.update(video_url=output.get('video_url'), usage=detail.get('usage'), finished_at=time.time())
                save(args.state, state)
                print(json.dumps({'model': name, **{k:v for k,v in entry.items() if k != 'video_url'}}), flush=True)
            if not pending:
                break
            time.sleep(min(settings.poll_interval, 30))
    return 0 if all(e.get('status') == 'SUCCEEDED' and e.get('video_url') for e in state['models'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
