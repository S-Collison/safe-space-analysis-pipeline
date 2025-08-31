#!/usr/bin/env python3
import os, sys, time, json, glob, pathlib
from datetime import datetime
import pandas as pd
from faster_whisper import WhisperModel

CFG = json.load(open("/opt/asr/config.json"))
MODEL_NAME = CFG.get("model","small")
DEVICE = CFG.get("device","cpu")
CTYPE = CFG.get("compute_type","int8_float16")
ROOTS = CFG.get("roots",[])
PATTERN = CFG.get("pattern","*_beam_clean.flac")
CSV_SUBDIR = CFG.get("csv_dirname","stt")
LANG = CFG.get("lang",None)
MAX_CONC = int(CFG.get("max_concurrency",1))

model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=CTYPE)

def already_done(wav_path: str) -> bool:
    p = pathlib.Path(wav_path)
    outdir = p.parent / CSV_SUBDIR
    outdir.mkdir(exist_ok=True)
    outcsv = outdir / (p.stem + ".csv")
    return outcsv.exists()

def transcribe_to_csv(wav_path: str):
    p = pathlib.Path(wav_path)
    outdir = p.parent / CSV_SUBDIR
    outdir.mkdir(exist_ok=True)
    outcsv = outdir / (p.stem + ".csv")

    segments, info = model.transcribe(
        str(p),
        language=LANG,
        vad_filter=True,
        word_timestamps=True,
        beam_size=5
    )

    rows = []
    for seg in segments:
        # segment row
        rows.append({
            "type": "segment",
            "start_s": round(seg.start,2),
            "end_s": round(seg.end,2),
            "text": seg.text.strip()
        })
        # optional word rows
        if seg.words:
            for w in seg.words:
                rows.append({
                    "type": "word",
                    "start_s": round(w.start,2) if w.start else "",
                    "end_s": round(w.end,2) if w.end else "",
                    "text": w.word
                })

    df = pd.DataFrame(rows, columns=["type","start_s","end_s","text"])
    df.to_csv(outcsv, index=False)
    # touch a READY marker for downstream indexing/search
    (outdir / (p.stem + ".READY")).touch()
    return str(outcsv)

def scan_once():
    work = []
    for root in ROOTS:
        for wav in sorted(glob.glob(os.path.join(root, PATTERN))):
            if not already_done(wav):
                work.append(wav)
    for path in work[:MAX_CONC]:
        try:
            out = transcribe_to_csv(path)
            print(f"[asr] {path} -> {out}")
        except Exception as e:
            print(f"[asr][ERR] {path}: {e}", file=sys.stderr)

if __name__ == "__main__":
    # one-shot mode to be used by a cron/timer every 2-5 minutes
    scan_once()

