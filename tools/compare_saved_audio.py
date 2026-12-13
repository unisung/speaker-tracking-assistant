"""Compare openai-whisper on the same saved WAVs; no live capture/VAD/ASD replay."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import sys
import time
import unicodedata
import wave

import numpy as np


def normalize_cer(text):
    """NFC; remove Unicode whitespace and punctuation; keep case/digits/symbols."""
    return ''.join(c for c in unicodedata.normalize('NFC', text)
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def edit_score(reference, hypothesis):
    ref, hyp = normalize_cer(reference), normalize_cer(hypothesis)
    if not ref:
        return None
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, a in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, b in enumerate(hyp, 1):
            cost, sub, delete, insert = previous[j - 1]
            diagonal = (cost + (a != b), sub + (a != b), delete, insert)
            cost, sub, delete, insert = previous[j]
            deletion = (cost + 1, sub, delete + 1, insert)
            cost, sub, delete, insert = current[j - 1]
            insertion = (cost + 1, sub, delete, insert + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda item: item[0]))
        previous = current
    errors, sub, delete, insert = previous[-1]
    return dict(reference_characters=len(ref), hypothesis_characters=len(hyp),
                substitutions=sub, deletions=delete, insertions=insert,
                errors=errors, cer=errors / len(ref))


def number(value, default=float('nan')):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def quality_checks(segment, config):
    logprob = number(segment.get('avg_logprob'))
    no_speech = number(segment.get('no_speech_prob'), 0)
    compression = number(segment.get('compression_ratio'), 0)
    failed = []
    if math.isfinite(logprob) and logprob < config.get('asr_min_logprob', -1.2):
        failed.append('avg_logprob')
    if no_speech > config.get('asr_max_no_speech', .6) and math.isfinite(logprob) and logprob < -1.0:
        failed.append('no_speech_with_low_logprob')
    if compression > 2.4:
        failed.append('compression_ratio')
    return failed


def read_wav(path):
    blob = path.read_bytes()
    with wave.open(io.BytesIO(blob), 'rb') as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
            raise ValueError(f'{path.name}: 16kHz mono PCM16 저장 WAV가 필요합니다.')
        pcm = handle.readframes(handle.getnframes())
    if not pcm:
        raise ValueError(f'{path.name}: 비어 있는 WAV입니다.')
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    return audio, hashlib.sha256(blob).hexdigest()


def read_references(path, known_files):
    references = {}
    if path is None:
        return references
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'filename', 'reference_text'}.issubset(reader.fieldnames or []):
            raise ValueError('참조 CSV에 filename,reference_text 열이 필요합니다.')
        for line, row in enumerate(reader, 2):
            filename = row['filename'].strip()
            if filename not in known_files:
                raise ValueError(f'참조 CSV {line}행: 세션에 없는 filename입니다: {filename}')
            if filename in references:
                raise ValueError(f'참조 CSV에 filename이 중복됩니다: {filename}')
            references[filename] = row['reference_text'] or ''
    return references


def timed_call(function, synchronize, clock):
    synchronize()
    started = clock()
    value = function()
    synchronize()
    return value, clock() - started


class OpenAIWhisperBackend:
    def __init__(self):
        import torch
        import whisper
        self.torch, self.whisper = torch, whisper

    def cuda_available(self):
        return self.torch.cuda.is_available()

    def available_models(self):
        return self.whisper.available_models()

    def synchronize(self, device):
        if device == 'cuda':
            self.torch.cuda.synchronize()

    def load(self, name, device, download_root):
        return self.whisper.load_model(name, device=device, download_root=download_root)

    def transcribe(self, model, audio, options):
        with self.torch.inference_mode():
            return model.transcribe(audio, **options)

    def release(self, device):
        gc.collect()
        if device == 'cuda':
            self.torch.cuda.empty_cache()

    def metadata(self, device):
        return {'backend': 'openai-whisper', 'whisper_version': str(getattr(self.whisper, '__version__', 'unknown')),
                'torch_version': str(self.torch.__version__), 'device': device,
                'gpu_name': self.torch.cuda.get_device_name(0) if device == 'cuda' else None,
                'python_version': platform.python_version()}


def make_row(model_name, filename, duration, elapsed, result, config, reference, sample_len, context_size):
    segments, accepted = [], []
    for index, segment in enumerate(result.get('segments', [])):
        failed = quality_checks(segment, config)
        text = str(segment.get('text', ''))
        tokens = segment.get('tokens')
        item = {'index': index, 'start': segment.get('start'), 'end': segment.get('end'),
                'text': text, 'failed_checks': failed, 'accepted_by_segment_quality': not failed,
                'returned_token_count': len(tokens) if isinstance(tokens, (list, tuple)) else None}
        for key in ('avg_logprob', 'no_speech_prob', 'compression_ratio'):
            value = number(segment.get(key))
            item[key] = value if math.isfinite(value) else None
        segments.append(item)
        if not failed and text.strip():
            accepted.append(text.strip())
    raw_text = str(result.get('text', ''))
    accepted_text = ' '.join(accepted)
    ref_status = ('unlabeled' if reference is None or not reference.strip() else
                  'usable' if normalize_cer(reference) else 'empty_after_normalization')
    total_tokens = sum(item['returned_token_count'] or 0 for item in segments)
    threshold = sample_len if sample_len is not None else context_size // 2 if context_size else None
    return {'model': model_name, 'filename': filename, 'status': 'ok', 'audio_seconds': duration,
            'inference_seconds': elapsed, 'rtf': elapsed / duration, 'raw_text': raw_text,
            'accepted_segment_text': accepted_text, 'segments': segments,
            'returned_segments': len(segments), 'quality_rejected_segments': sum(bool(s['failed_checks']) for s in segments),
            'empty_raw_output': not raw_text.strip(), 'empty_accepted_output': not accepted_text.strip(),
            'returned_total_token_count': total_tokens,
            'segments_without_token_counts': sum(s['returned_token_count'] is None for s in segments),
            'sample_len_threshold_for_heuristic': threshold,
            'sample_len_threshold_source': 'explicit' if sample_len is not None else 'model_text_context_half' if context_size else 'unknown',
            'possible_token_cap_reached': total_tokens >= threshold if threshold is not None else None,
            'decoder_end_reason': 'not_observed', 'reference_status': ref_status,
            'reference_text': reference if ref_status != 'unlabeled' else None,
            'raw_cer': edit_score(reference, raw_text) if ref_status == 'usable' else None,
            'accepted_cer': edit_score(reference, accepted_text) if ref_status == 'usable' else None}


def model_summary(rows, selected, references):
    good = [row for row in rows if row['status'] == 'ok']
    summary = {'selected_clips': len(selected), 'completed_clips': len(good),
               'error_clips': sum(row['status'] == 'error' for row in rows),
               'not_run_clips': len(selected) - len(rows),
               'labeled_selected_clips': sum(bool(normalize_cer(references.get(path.name, ''))) for path in selected),
               'unlabeled_completed_clips': sum(row['reference_status'] == 'unlabeled' for row in good),
               'empty_raw_outputs': sum(row['empty_raw_output'] for row in good),
               'empty_accepted_outputs': sum(row['empty_accepted_output'] for row in good)}
    if good:
        times = [row['inference_seconds'] for row in good]
        summary['inference_seconds'] = {'median': float(np.median(times)), 'p95_linear': float(np.quantile(times, .95)), 'max': max(times)}
    for key in ('raw_cer', 'accepted_cer'):
        scores = [row[key] for row in good if row[key] is not None]
        ref_chars = sum(score['reference_characters'] for score in scores)
        errors = sum(score['errors'] for score in scores)
        summary[key] = {'labeled_clips_scored': len(scores), 'reference_characters': ref_chars,
                        'errors': errors, 'cer': errors / ref_chars if ref_chars else None,
                        'substitutions': sum(s['substitutions'] for s in scores),
                        'deletions': sum(s['deletions'] for s in scores),
                        'insertions': sum(s['insertions'] for s in scores)}
    summary['labeled_clips_not_scored'] = summary['labeled_selected_clips'] - summary['raw_cer']['labeled_clips_scored']
    return summary


def save_outputs(output, report):
    (output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    fields = ['model', 'filename', 'status', 'audio_seconds', 'inference_seconds', 'rtf', 'raw_text',
              'accepted_segment_text', 'returned_segments', 'quality_rejected_segments',
              'returned_total_token_count', 'possible_token_cap_reached', 'reference_status',
              'reference_text', 'raw_cer', 'accepted_cer', 'error']
    with (output / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report['results']:
            flat = {key: row.get(key) for key in fields}
            for key in ('raw_cer', 'accepted_cer'):
                flat[key] = row.get(key, {}).get('cer') if row.get(key) else None
            writer.writerow(flat)


def run_comparison(args, backend_factory=OpenAIWhisperBackend, clock=time.perf_counter):
    session = Path(args.session).expanduser().resolve(strict=True)
    output = Path(args.output).expanduser().resolve()
    if output == session or output.is_relative_to(session):
        raise ValueError('출력 폴더는 원본 세션 폴더 밖이어야 합니다.')
    if output.exists():
        raise ValueError('출력 폴더가 이미 있습니다. 덮어쓰지 않으므로 새 경로를 지정하세요.')
    config = json.loads((session / 'config.json').read_text(encoding='utf-8-sig'))
    files = {int(match.group(1)): path for path in session.glob('utterance_*.wav')
             if (match := re.fullmatch(r'utterance_(\d+)\.wav', path.name))}
    if len(files) != sum(bool(re.fullmatch(r'utterance_\d+\.wav', p.name)) for p in session.glob('utterance_*.wav')):
        raise ValueError('같은 clip 번호를 가진 WAV가 중복되어 있습니다.')
    requested = args.clips if args.clips is not None else sorted(files)
    if not requested or len(set(requested)) != len(requested) or any(i not in files for i in requested):
        raise ValueError('중복 없이 존재하는 clip 번호를 지정하세요. 기본값은 모든 WAV입니다.')
    selected = [files[i] for i in requested]
    references = read_references(args.references, {path.name for path in files.values()})
    manifest = []
    for path in selected:
        if path.resolve().parent != session:
            raise ValueError('세션 바깥을 가리키는 WAV는 읽지 않습니다.')
        audio, digest = read_wav(path)
        manifest.append({'filename': path.name, 'sha256': digest, 'audio_seconds': len(audio) / 16000})
    models = args.models or [config.get('whisper_model', 'small')]
    if len(set(models)) != len(models):
        raise ValueError('모델 이름을 중복 지정하지 마세요.')
    for key, default in [('asr_min_logprob', -1.2), ('asr_max_no_speech', .6)]:
        if not math.isfinite(number(config.get(key, default))):
            raise ValueError(f'config의 {key}가 유효한 숫자가 아닙니다.')
    setup_started = clock()
    backend = backend_factory()
    device = ('cuda' if backend.cuda_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not backend.cuda_available():
        raise ValueError('CUDA를 사용할 수 없습니다. --device cpu 또는 auto로 명시적으로 실행하세요.')
    if any(model not in backend.available_models() for model in models):
        raise ValueError('설치된 openai-whisper가 지원하지 않는 모델입니다: ' + ', '.join(models))
    synchronize = lambda: backend.synchronize(device)
    synchronize()
    setup_seconds = clock() - setup_started
    options = {'language': config.get('language', 'ko'), 'fp16': device == 'cuda',
               'beam_size': args.beam_size, 'temperature': 0.0, 'condition_on_previous_text': False,
               'initial_prompt': args.initial_prompt if args.initial_prompt is not None else config.get('initial_prompt'),
               'word_timestamps': True, 'verbose': None,
               'no_speech_threshold': config.get('asr_max_no_speech', .6),
               'logprob_threshold': -1.0, 'compression_ratio_threshold': 2.4}
    if args.sample_len is not None:
        options['sample_len'] = args.sample_len
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
              'source_session': str(session), 'source_config': config, 'backend': backend.metadata(device),
              'backend_setup_seconds': setup_seconds, 'transcribe_options': options,
              'model_cache_directory': args.download_root,
              'reference_csv': str(Path(args.references).resolve()) if args.references else None,
              'reference_files_not_selected': sorted(set(references) - {p.name for p in selected}),
              'input_manifest': manifest, 'models': [], 'results': [],
              'notes': ['Saved WAV ASR experiment only; live VAD/ASD/word-VAD/overlap suppression/UI are not replayed.',
                        'accepted_segment_text means segment-quality checks only, not live final rows.',
                        'No accuracy metric for unlabeled clips. Corpus CER sums edit errors/reference characters over labeled successful clips.',
                        'CER: NFC, remove Unicode whitespace/punctuation, preserve case, digits and symbols.',
                        'Token counts are returned segment tokens and may include timestamps/special tokens; summed counts can span windows.',
                        'possible_token_cap_reached is a heuristic, not a known decoder stop reason or proven truncation.',
                        'One model at a time; setup/load/warmup excluded from synchronized per-WAV inference timing.']}
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'reference_template.csv').open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['filename', 'reference_text'])
        writer.writerows((path.name, '') for path in selected)
    save_outputs(output, report)
    try:
        for model_name in models:
            model = None
            entry = {'model': model_name, 'status': 'loading', 'warmup_audio_seconds': 1.0}
            report['models'].append(entry)
            model_rows = []
            try:
                print(f'[{model_name}] 로드 및 warmup ({device})', file=sys.stderr, flush=True)
                model, entry['load_seconds'] = timed_call(lambda: backend.load(model_name, device, args.download_root), synchronize, clock)
                context_size = getattr(getattr(model, 'dims', None), 'n_text_ctx', None)
                entry['model_text_context'] = context_size
                entry['status'] = 'warming_up'
                _, entry['warmup_seconds'] = timed_call(lambda: backend.transcribe(model, np.zeros(16000, np.float32), options), synchronize, clock)
                entry['status'] = 'running'
                for path, info in zip(selected, manifest):
                    try:
                        audio, digest = read_wav(path)
                        if digest != info['sha256']:
                            raise ValueError('실험 도중 입력 WAV가 변경됐습니다.')
                        result, elapsed = timed_call(lambda: backend.transcribe(model, audio, options), synchronize, clock)
                        row = make_row(model_name, path.name, info['audio_seconds'], elapsed, result, config,
                                       references.get(path.name), args.sample_len, context_size)
                    except Exception as exc:
                        row = {'model': model_name, 'filename': path.name, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
                    model_rows.append(row)
                    report['results'].append(row)
                    progress = (f'{row["inference_seconds"]:.3f}s / RTF {row["rtf"]:.3f}'
                                if row['status'] == 'ok' else 'error (상세는 결과 파일)')
                    print(f'[{model_name}] {len(model_rows)}/{len(selected)} {path.name}: {progress}',
                          file=sys.stderr, flush=True)
                entry['status'] = 'completed' if all(r['status'] == 'ok' for r in model_rows) else 'completed_with_errors'
            except Exception as exc:
                entry['error'] = f'{type(exc).__name__}: {exc}'
                entry['failed_phase'] = entry['status']
                entry['status'] = 'error'
            finally:
                entry['summary'] = model_summary(model_rows, selected, references)
                del model
                backend.release(device)
                save_outputs(output, report)
        report['status'] = 'completed' if all(m['status'] == 'completed' for m in report['models']) else 'completed_with_errors'
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save_outputs(output, report)
    return report


def positive_integer(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('양의 정수가 필요합니다.')
    return parsed


def main(argv=None, backend_factory=OpenAIWhisperBackend, clock=time.perf_counter):
    parser = argparse.ArgumentParser(description='같은 저장 WAV의 openai-whisper 비교; 원본 수정·실시간 캡처 없음')
    parser.add_argument('session', help='config.json과 utterance_*.wav가 있는 개별 세션 폴더')
    parser.add_argument('--clips', nargs='+', type=positive_integer, help='정수 clip ID 목록. 생략하면 전체')
    parser.add_argument('--models', nargs='+', help='small turbo 등. 생략하면 config의 Whisper 모델')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--beam-size', type=positive_integer, default=None, help='기본 greedy(None); 예: 5')
    parser.add_argument('--sample-len', type=positive_integer, default=None, help='명시한 경우에만 디코딩 길이 옵션 전달; 잘림 가능')
    parser.add_argument('--initial-prompt', default=None, help='선택 어휘 문맥. 생략하면 config.initial_prompt')
    parser.add_argument('--references', type=Path, help='filename,reference_text CSV. 빈 참조는 미측정')
    parser.add_argument('--download-root', default=os.getenv('WHISPER_CACHE'), help='모델 캐시 위치; 기본 WHISPER_CACHE. 없는 모델은 라이브러리 기본 다운로드 동작')
    parser.add_argument('--output', required=True, help='원본 밖의 새 출력 폴더; 기존 경로 덮어쓰기 금지')
    args = parser.parse_args(argv)
    try:
        report = run_comparison(args, backend_factory, clock)
        print(f"상태: {report['status']} / 결과: {Path(args.output).resolve()}")
        return 0 if report['status'] == 'completed' else 130 if report['status'] == 'interrupted' else 1
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, wave.Error) as exc:
        print(f'비교 실행 실패: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
