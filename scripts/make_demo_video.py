"""Records the narrated demo video (about 55 seconds) from the live web app.

What it does, in order:
  1. Turns each voiceover line into speech (Microsoft's online voices, via edge-tts).
  2. Measures every line, so each scene stays on screen exactly as long as its line plus a short pause.
  3. Opens the app in video mode (Chrome, invisible), which runs both flows through the real backend
     and checks they produce what the voiceover says.
  4. Plays the scenes on that schedule while capturing every painted frame.
  5. Joins the frames and the voice into data/demo_video/demo_<voice>.mp4, plus a matching .srt.

Needs the API serving the built web app on :8000 (python scripts/serve.py), Google Chrome, and:
    pip install edge-tts playwright imageio-ffmpeg

Usage:
    python scripts/make_demo_video.py                         # default voice
    python scripts/make_demo_video.py --voice en-US-AvaMultilingualNeural
    python scripts/make_demo_video.py --samples               # only the intro, in a few voices, to choose one
    python scripts/make_demo_video.py --stills 3,10,25        # PNG stills from the last video, for checking
    python scripts/make_demo_video.py --thumbnail 41.5        # 1920x1080 thumbnail from that second
"""

import argparse
import asyncio
import base64
import hashlib
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "demo_video"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FRONTEND = "http://localhost:8000/?video"

RATE = 24000  # edge-tts speaks at 24 kHz; everything is mixed as 16-bit mono at this rate
BYTES_PER_MS = RATE * 2 // 1000

LEAD_MS = 250  # silence at the start of each scene, so the picture changes just before the voice
GAP_MS = 300  # pause between two lines inside one scene
TAIL_MS = 450  # pause after the last line of a scene
MIN_ZOOM_SPEECH_MS = 1500  # no zoom on lines shorter than this
SPEECH_RATE = "+5%"  # a touch quicker than the default, still calm
SILENCE_LEVEL = 400  # samples quieter than this (out of 32767) count as silence when trimming
EDGE_KEEP_MS = 60  # keep a little room before the first and after the last sound of a line
MAX_TOTAL_MS = 60_000
VIEWPORT = {"width": 1920, "height": 1080}
# Chrome's frame capture ignores device scale, so render at full 1080p and enlarge the page with CSS zoom
# instead. 1.25 gives the layout of a 1536x864 window: at 1.5 (1280x720) the policy library is too narrow
# and document names get cut off.
ZOOM = 1.25
PAGE_STYLE = f"body {{ zoom: {ZOOM}; height: calc(100dvh / {ZOOM}); }}"

DEFAULT_VOICE = "en-US-AndrewMultilingualNeural"
SAMPLE_VOICES = [
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-AvaMultilingualNeural",
    "en-US-EmmaMultilingualNeural",
]

INTRO = (
    "HR assistants answer from company documents, but not everyone may see everything. "
    "This one checks permissions before the AI reads a single word."
)
# The intro card reveals one item when the voice reaches each of these words, in this order.
INTRO_CUE_WORDS = ["HR", "not", "This"]

SALARY_DOC = "17-compensation-bonus-policy"

# (flow, stages shown in the scene, [(line, zoom settings)], extra hold ms)
# Zoom settings: focus = CSS selector to zoom into; focusAfterStage / focusDelay = wait for it to be on screen.
SCENES = [
    ("lena", [1], [("Lena is a junior engineer in Munich.", {"focus": "[data-demo='block-1']"})], 0),
    ("lena", [2], [("She asks for the salary bands of a lead engineer.", {"focus": "[data-demo='block-2']"})], 0),
    ("lena", [3], [("Before searching, nine of twenty-five documents are locked for her.", {})], 400),
    ("lena", [4], [("Ten paragraphs match her question, but they are locked, so the AI never sees them.",
                    {"focus": "[data-demo='blocked']", "focusDelay": 1100})], 0),
    ("lena", [5, 6], [("The AI tells her it has no access and points her to HR.", {})], 1500),
    ("silke", [1], [("Now Silke, an HR partner, asks the same question.", {"focus": "[data-demo='block-1']"})], 0),
    ("silke", [3, 4], [("Her role unlocks the salary policy.", {"focus": f"[data-doc='{SALARY_DOC}']"})], 300),
    ("silke", [5, 6], [("The AI answers with the real salary bands and shows its source.",
                        {"focus": "[data-demo='answer']", "focusAfterStage": 6, "focusDelay": 1300})], 1800),
]
END_LINES = ["We tested it with 262 attack attempts.", "Zero leaks."]
END_HOLD_MS = 600


# ---------- voice ----------

async def speak(text: str, voice: str, folder: Path) -> tuple[bytes, list[tuple[str, int]]]:
    """Returns the line as raw 16-bit mono PCM plus (word, start ms) pairs. Cached per voice and text."""
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{voice}|{SPEECH_RATE}|{text}".encode()).hexdigest()[:16]
    mp3, words_file = folder / f"{key}.mp3", folder / f"{key}.words"
    if not mp3.exists():
        for attempt in range(1, 5):  # the free voice service sometimes returns nothing; just ask again
            words, audio = [], bytearray()
            try:
                async for chunk in edge_tts.Communicate(text, voice, rate=SPEECH_RATE, boundary="WordBoundary").stream():
                    if chunk["type"] == "audio":
                        audio += chunk["data"]
                    elif chunk["type"] == "WordBoundary":
                        words.append(f"{chunk['text']}\t{chunk['offset'] // 10_000}")  # offset is in 100 ns units
            except edge_tts.exceptions.NoAudioReceived:
                pass
            if audio:
                break
            print(f"  no audio for {text[:40]!r}, retry {attempt}")
            await asyncio.sleep(2 * attempt)
        if not audio:
            raise RuntimeError(f"No audio came back for: {text}")
        mp3.write_bytes(audio)
        words_file.write_text("\n".join(words), encoding="utf-8")
    pcm = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(mp3), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
        capture_output=True, check=True,
    ).stdout
    words = [(w, int(ms)) for w, ms in (line.split("\t") for line in words_file.read_text(encoding="utf-8").splitlines())]
    # The service pads each line with silence; cut it so the pauses are only the ones chosen above.
    samples = memoryview(pcm).cast("h")
    loud = [i for i in range(0, len(samples), 48) if abs(samples[i]) > SILENCE_LEVEL]
    if loud:
        first = max(0, loud[0] - EDGE_KEEP_MS * RATE // 1000)
        last = min(len(samples), loud[-1] + EDGE_KEEP_MS * RATE // 1000)
        pcm = pcm[first * 2:last * 2]
        words = [(w, max(0, ms - first * 1000 // RATE)) for w, ms in words]
    return pcm, words


def length_ms(pcm: bytes) -> int:
    return len(pcm) // BYTES_PER_MS


async def build_voiceover(voice: str):
    """Returns (timeline for the page, [(start ms, pcm)], [(start ms, text, words, length ms)], total ms)."""
    cache = OUT / "tts" / voice
    clips: list[tuple[int, bytes]] = []
    spoken: list[tuple[int, str, list[tuple[str, int]], int]] = []
    scenes = []

    intro_pcm, intro_words = await speak(INTRO, voice, cache)
    cues, search_from = [], 0
    for cue in INTRO_CUE_WORDS:
        index = next(i for i in range(search_from, len(intro_words)) if intro_words[i][0] == cue)
        cues.append(LEAD_MS + intro_words[index][1])
        search_from = index + 1
    clips.append((LEAD_MS, intro_pcm))
    spoken.append((LEAD_MS, INTRO, intro_words, length_ms(intro_pcm)))
    clock = LEAD_MS + length_ms(intro_pcm) + TAIL_MS
    scenes.append({"kind": "intro", "start": 0, "dur": clock, "cues": cues, "lines": []})

    for flow, stages, lines, extra in SCENES:
        start, at, out_lines = clock, clock + LEAD_MS, []
        for i, (text, zoom) in enumerate(lines):
            pcm, words = await speak(text, voice, cache)
            clips.append((at, pcm))
            spoken.append((at, text, words, length_ms(pcm)))
            line = {"start": at, "dur": length_ms(pcm)}
            if zoom.get("focus") and length_ms(pcm) >= MIN_ZOOM_SPEECH_MS:
                line.update(zoom)
            out_lines.append(line)
            at += length_ms(pcm) + (GAP_MS if i < len(lines) - 1 else 0)
        clock = at + TAIL_MS + extra
        out_lines[-1]["dur"] = clock - out_lines[-1]["start"]  # the last line's zoom may last to the scene's end
        scenes.append({"kind": "flow", "flow": flow, "stages": stages, "start": start, "dur": clock - start, "lines": out_lines})

    start, at, cues = clock, clock + LEAD_MS, []
    for i, text in enumerate(END_LINES):
        pcm, words = await speak(text, voice, cache)
        clips.append((at, pcm))
        spoken.append((at, text, words, length_ms(pcm)))
        cues.append(at)
        at += length_ms(pcm) + (GAP_MS if i < len(END_LINES) - 1 else 0)
    clock = at + TAIL_MS + END_HOLD_MS
    scenes.append({"kind": "end", "start": start, "dur": clock - start, "cues": cues, "lines": []})

    return {"scenes": scenes, "total": clock}, clips, spoken, clock


def write_audio(clips: list[tuple[int, bytes]], total_ms: int, path: Path) -> None:
    track = bytearray(total_ms * BYTES_PER_MS)
    for start_ms, pcm in clips:
        offset = start_ms * BYTES_PER_MS
        if offset + len(pcm) > len(track):
            raise RuntimeError("A voice line runs past the end of the video")
        track[offset:offset + len(pcm)] = pcm
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(bytes(track))


# ---------- captions ----------

def _clean(word: str) -> str:
    return re.sub(r"[^\w]", "", word).lower()


def caption_cues(spoken, max_chars: int = 42) -> list[tuple[int, int, str]]:
    """Short caption cues timed by the voice's own word timings."""
    cues = []
    for start, text, words, length in spoken:
        tokens = text.split()
        # Give each written word the time of the spoken word it matches; fall back to the previous time.
        times, w, last = [], 0, 0
        for token in tokens:
            c = _clean(token)
            for j in range(w, min(w + 4, len(words))):
                b = _clean(words[j][0])
                if b and (b == c or c.startswith(b) or b.startswith(c)):
                    last, w = words[j][1], j + 1
                    break
            times.append(last)
        def width(idx: list[int]) -> int:
            return len(" ".join(tokens[k] for k in idx))

        def split(idx: list[int]) -> list[list[int]]:
            """Halves a too-long cue at its most balanced break, preferring one after punctuation."""
            if width(idx) <= max_chars or len(idx) < 2:
                return [idx]
            best = min(
                range(1, len(idx)),
                key=lambda c: abs(width(idx[:c]) - width(idx[c:])) - (12 if tokens[idx[c - 1]].endswith((".", ",", "?", ":")) else 0),
            )
            return split(idx[:best]) + split(idx[best:])

        # Sentences first, then each sentence halved until every cue is short.
        chunks, current = [], []
        for i, token in enumerate(tokens):
            current.append(i)
            if token.endswith((".", "?")):
                chunks += split(current)
                current = []
        if current:
            chunks += split(current)
        for k, chunk in enumerate(chunks):
            begin = start + times[chunk[0]]
            end = start + (times[chunks[k + 1][0]] if k + 1 < len(chunks) else length)
            cues.append((begin, max(end, begin + 400), " ".join(tokens[i] for i in chunk)))
    return cues


def write_srt(cues, path: Path) -> None:
    def ts(ms: int) -> str:
        return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    path.write_text(
        "\n".join(f"{n}\n{ts(a)} --> {ts(b)}\n{text}\n" for n, (a, b, text) in enumerate(cues, 1)),
        encoding="utf-8",
    )


# ---------- picture ----------

def check_flows(flows: dict) -> None:
    """Fails loudly if what the app produced does not match what the voiceover says."""
    lena, silke = flows.get("lena"), flows.get("silke")
    problems = []
    if not lena or not silke:
        raise RuntimeError(f"Video mode did not run both flows: {list(flows)}")
    if lena["totalDocs"] != 25:
        problems.append(f"expected 25 documents, the app has {lena['totalDocs']}")
    if lena["lockedDocs"] != 9:
        problems.append(f"Lena should have 9 locked documents, has {lena['lockedDocs']}")
    if lena["blockedParagraphs"] != 10:
        problems.append(f"Lena should have 10 matched-but-locked paragraphs, has {lena['blockedParagraphs']}")
    if SALARY_DOC not in lena["locked"]:
        problems.append("the salary policy is not locked for Lena")
    if not lena["answerGenerated"] or "HR" not in lena["answer"]:
        problems.append("Lena's answer does not point her to HR")
    if SALARY_DOC in silke["locked"]:
        problems.append("the salary policy is locked for Silke")
    for band in ("85,000", "97,000", "110,000"):
        if band not in silke["answer"]:
            problems.append(f"Silke's answer is missing {band}")
    for name in ("lena", "silke"):
        if flows[name]["invalidCitations"]:
            problems.append(f"{name}'s answer has invalid sources")
    if problems:
        raise RuntimeError("The app does not match the voiceover:\n  " + "\n  ".join(problems))


async def record(timeline: dict, total_ms: int, frames_dir: Path) -> tuple[list[tuple[float, Path]], float]:
    """Plays the timeline in the page and captures every frame. Returns (frames with times in s, start time in s)."""
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    frames: list[tuple[float, Path]] = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", headless=True)
        context = await browser.new_context(viewport=VIEWPORT, color_scheme="dark")
        page = await context.new_page()
        await page.goto(FRONTEND)
        await page.add_style_tag(content=PAGE_STYLE)
        print("Running both flows through the backend...")
        await page.wait_for_function("window.__demo && (window.__demo.ready || window.__demo.error)", timeout=300_000)
        demo = await page.evaluate("({ error: window.__demo.error, flows: window.__demo.flows })")
        if demo["error"]:
            raise RuntimeError(f"Video mode failed: {demo['error']}")
        check_flows(demo["flows"])
        print("Flows as expected: Lena", demo["flows"]["lena"]["lockedDocs"], "locked documents,",
              demo["flows"]["lena"]["blockedParagraphs"], "locked matches; Silke gets the bands")
        await page.wait_for_timeout(800)  # fonts and the first layout settle

        cdp = await context.new_cdp_session(page)

        async def on_frame(event):
            path = frames_dir / f"{len(frames):05d}.jpg"
            path.write_bytes(base64.b64decode(event["data"]))
            frames.append((event["metadata"]["timestamp"], path))
            await cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": VIEWPORT["width"], "maxHeight": VIEWPORT["height"]})
        await asyncio.sleep(1)  # make sure a first frame exists before the video starts
        started_ms = await page.evaluate("t => (window.__demo_t0 = window.__demo.start(t))", timeline)
        print(f"Recording {total_ms / 1000:.1f} s...")
        await asyncio.sleep(total_ms / 1000 + 1)
        await cdp.send("Page.stopScreencast")
        missing = await page.evaluate("window.__demo.missing")
        zooms = await page.evaluate("window.__demo.zooms.map(z => [(z.at - window.__demo_t0) / 1000, z.focus, z.transform])")
        await browser.close()
    for at, focus, transform in zooms:
        print(f"  zoom at {at:5.1f} s on {focus}: {transform}")
    if missing:
        raise RuntimeError(f"These zoom targets were not on screen when needed: {missing}")
    return frames, started_ms / 1000


def write_video(frames, started: float, total_ms: int, audio: Path, out: Path, work: Path) -> None:
    end = started + total_ms / 1000
    # The last frame painted before the start becomes the first picture; later frames follow at their real times.
    before = [f for f in frames if f[0] <= started]
    timed = ([(started, before[-1][1])] if before else []) + [f for f in frames if started < f[0] < end]
    if not timed:
        raise RuntimeError("No frames were captured")
    lines = []
    for (at, path), nxt in zip(timed, timed[1:] + [(end, None)]):
        lines += [f"file '{path.resolve().as_posix()}'", f"duration {max(nxt[0] - at, 0.001):.4f}"]
    lines.append(f"file '{timed[-1][1].resolve().as_posix()}'")
    concat = work / "frames.txt"
    concat.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat), "-i", str(audio),
         "-vf", "fps=30,scale=in_range=full:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "18", "-preset", "slow",
         "-c:a", "aac", "-b:a", "192k", "-t", f"{total_ms / 1000:.3f}", "-movflags", "+faststart", str(out)],
        check=True,
    )


def grab(video: Path, seconds: float, out: Path) -> None:
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-ss", f"{seconds:.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", "scale=1920:1080", str(out)],
        check=True,
    )


def latest_video(voice: str) -> Path:
    video = OUT / f"demo_{voice}.mp4"
    if not video.exists():
        sys.exit(f"No video yet at {video}. Record it first.")
    return video


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--samples", action="store_true", help="only write the intro in a few voices")
    parser.add_argument("--stills", help="comma-separated seconds: write PNG stills from the last video")
    parser.add_argument("--thumbnail", type=float, help="write a 1920x1080 thumbnail from this second of the last video")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.samples:
        for voice in SAMPLE_VOICES:
            pcm, _ = await speak(INTRO, voice, OUT / "tts" / voice)
            write_audio([(0, pcm)], length_ms(pcm) + 300, OUT / f"sample_{voice}.wav")
            print("wrote", OUT / f"sample_{voice}.wav")
        return
    if args.stills:
        video, folder = latest_video(args.voice), OUT / "stills"
        folder.mkdir(exist_ok=True)
        for s in args.stills.split(","):
            grab(video, float(s), folder / f"still_{float(s):05.1f}s.png")
        print("wrote stills to", folder)
        return
    if args.thumbnail is not None:
        out = OUT / "thumbnail.png"
        grab(latest_video(args.voice), args.thumbnail, out)
        print("wrote", out)
        return

    timeline, clips, spoken, total_ms = await build_voiceover(args.voice)
    print(f"Voiceover: {total_ms / 1000:.1f} s")
    if total_ms > MAX_TOTAL_MS:
        raise RuntimeError(f"The video would be {total_ms / 1000:.1f} s, over the 60 s limit. Shorten the script.")
    work = OUT / "work"
    audio = work / "voice.wav"
    work.mkdir(parents=True, exist_ok=True)
    write_audio(clips, total_ms, audio)

    frames, started = await record(timeline, total_ms, work / "frames")
    print(f"Captured {len(frames)} frames")
    out = OUT / f"demo_{args.voice}.mp4"
    write_video(frames, started, total_ms, audio, out, work)
    write_srt(caption_cues(spoken), out.with_suffix(".srt"))
    print("Done:", out, "and", out.with_suffix(".srt").name)


if __name__ == "__main__":
    start = time.time()
    asyncio.run(main())
    print(f"Took {time.time() - start:.0f} s")
