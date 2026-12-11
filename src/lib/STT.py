from collections import deque
import queue
import threading
import traceback
from concurrent.futures import Future
from time import perf_counter, sleep, time
from typing import Callable, Literal, final

import speech_recognition as sr
from pysilero_vad import SileroVoiceActivityDetector

from .Audio import PCMInput
from .Logger import (
    AudioUsageStats,
    LatencyUsageStats,
    TextUsageStats,
    log,
    log_stt_usage,
    observe,
    show_chat_message,
)
from .Models import LLMError, STTModel, StreamingSTTModel


class _StreamingUtterance:
    """Run streaming inference away from the microphone read loop."""

    def __init__(self):
        self.chunks: queue.Queue[bytes | None] = queue.Queue()
        self.cancelled = threading.Event()
        self.result: Future[tuple[str, float]] = Future()

    def decode(self, model: StreamingSTTModel) -> None:
        if not self.result.set_running_or_notify_cancel():
            return
        try:
            result = self._decode(model)
        except BaseException as error:
            self.result.set_exception(error)
        else:
            self.result.set_result(result)

    def _decode(self, model: StreamingSTTModel) -> tuple[str, float]:
        if self.cancelled.is_set():
            return "", 0.0
        started = perf_counter()
        stream = model.create_stream()
        elapsed = perf_counter() - started
        while not self.cancelled.is_set():
            pcm = self.chunks.get()
            if self.cancelled.is_set():
                break
            started = perf_counter()
            if pcm is None:
                text = stream.finish()
                return text, elapsed + perf_counter() - started
            stream.accept_audio(pcm)
            elapsed += perf_counter() - started
        return "", elapsed

    def accept_audio(self, pcm: bytes) -> None:
        if not self.result.done():
            self.chunks.put(pcm)

    def finish(self) -> tuple[str, float]:
        self.chunks.put(None)
        return self.result.result()

    def cancel(self) -> None:
        self.cancelled.set()
        self.result.cancel()
        self.chunks.put(None)


def _decode_streaming_utterances(
    model: StreamingSTTModel, utterances: queue.SimpleQueue[_StreamingUtterance | None],
) -> None:
    while (utterance := utterances.get()) is not None:
        utterance.decode(model)


@final
class STTResult:
    def __init__(self, text: str, audio: sr.AudioData, timestamp: float):
        self.text = text
        self.audio = audio
        self.timestamp = timestamp

    def __str__(self):
        return self.text

    def __repr__(self):
        return self.text

@final
class STT:
    listening = False
    recording = False
    resultQueue = queue.Queue()

    def __init__(self, stt_model: STTModel | None, input_device_name, required_word=None):
        self.stt_model = stt_model
        self.vad = SileroVoiceActivityDetector()
        self.input_device_name = input_device_name
        self.required_word = required_word
        self.continuous_listening_paused = False
        self.continuous_listening_paused_for_response = False

        self.rate=16000
        self.sample_width = 2
        self.frames_per_buffer=self.vad.chunk_bytes() // 2

        self.vad_threshold = 0.2
        self.phrase_end_pause = 1.0
        self._skip_vad_local = threading.local()
        self.on_voice_start: Callable[[], None] | None = None
        self.on_result: Callable[[], None] | None = None
        self._ptt_preroll_enabled = False
        self._ptt_preroll_lock = threading.Lock()
        self._ptt_preroll_frames: deque[bytes] = deque(maxlen=max(2, int(0.12 * self.rate / max(1, self.frames_per_buffer))))
        self._ptt_active_frames: list[bytes] | None = None
        self._ptt_stop_event = threading.Event()
        self._ptt_thread: threading.Thread | None = None

    def _notify_voice_start(self) -> None:
        cb = self.on_voice_start
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def _notify_result(self) -> None:
        cb = self.on_result
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def enable_ptt_preroll(self) -> None:
        """Keep the capture stream warm in PTT mode with a ~120ms pre-roll buffer to eliminate device-open clipping."""
        if self.stt_model is None or self._ptt_preroll_enabled:
            return
        self._ptt_preroll_enabled = True
        self._ptt_stop_event.clear()
        t = threading.Thread(target=self._ptt_preroll_loop, name="ptt-preroll", daemon=True)
        self._ptt_thread = t
        t.start()

    def _ptt_preroll_loop(self) -> None:
        backoff = 1
        while self._ptt_preroll_enabled and not self._ptt_stop_event.is_set():
            source: PCMInput | None = None
            try:
                source = self._get_microphone()
                backoff = 1
                while self._ptt_preroll_enabled and not self._ptt_stop_event.is_set():
                    buf = self._read_stream_buffer(source)
                    if not buf:
                        break
                    with self._ptt_preroll_lock:
                        if self._ptt_active_frames is not None:
                            self._ptt_active_frames.append(buf)
                        else:
                            self._ptt_preroll_frames.append(buf)
            except Exception as error:
                log('error', 'PTT pre-roll microphone error', error, traceback.format_exc())
                sleep(backoff)
                backoff = min(backoff * 2, 16)
            finally:
                if source is not None:
                    try:
                        source.close()
                    except Exception:
                        pass

    def listen_once_start(self):
        log('debug', 'listen_once_start')
        if self.stt_model is None:
            return
        if self.listening:
            return
        self.listening = True
        self._notify_voice_start()
        if self._ptt_preroll_enabled:
            with self._ptt_preroll_lock:
                self._ptt_active_frames = list(self._ptt_preroll_frames)
                self._ptt_preroll_frames.clear()
            self.recording = True
            self._ptt_start_timestamp = time()
            return
        threading.Thread(target=self._listen_once_thread, daemon=True).start()

    def listen_once_end(self):
        log('debug', 'listen_once_end')
        self.listening = False
        if self._ptt_preroll_enabled:
            with self._ptt_preroll_lock:
                frames = self._ptt_active_frames
                self._ptt_active_frames = None
            self.recording = False
            if frames:
                timestamp = getattr(self, "_ptt_start_timestamp", time())
                audio_raw = b''.join(frames)
                audio_data = sr.AudioData(audio_raw, self.rate, self.sample_width)
                threading.Thread(
                    target=self._transcribe_and_enqueue,
                    args=(audio_data, timestamp, False),
                    name="ptt-transcribe",
                    daemon=True,
                ).start()

    def _transcribe_and_enqueue(
        self,
        audio_data: sr.AudioData,
        timestamp: float,
        already_vad_checked: bool,
    ) -> None:
        try:
            self._skip_vad_local.skip = already_vad_checked
            try:
                text = self._transcribe(audio_data)
            finally:
                self._skip_vad_local.skip = False
            if text:
                self.resultQueue.put(STTResult(text, audio_data, timestamp))
                self._notify_result()
        except Exception as error:
            log('error', 'Speech recognition error', error, traceback.format_exc())
            show_chat_message('error', 'Speech recognition error:', error)

    def _listen_once_thread(self):
        """
        Push to talk like functionality, immediately records audio and sends it to the OpenAI API, bypassing the VAD.
        """
        # print('Running STT in PTT mode')
        log('debug', 'listen_once_thread start')
        source = None
        self.recording = True
        text = None
        try:
            source = self._get_microphone()
            timestamp = time()
            frames = []
            while self.listening:
                buffer = self._read_stream_buffer(source)
                if len(buffer) == 0: break  # reached end of the stream
                frames.append(buffer)
            source.close()
            source = None

            audio_raw = b''.join(frames)
            audio_data = sr.AudioData(audio_raw, self.rate, self.sample_width)
            text = self._transcribe(audio_data)
        except Exception as error:
            log('error', 'Speech recognition error', error, traceback.format_exc())
            show_chat_message('error', 'Speech recognition error:', error)
        finally:
            try:
                if source is not None:
                    source.close()
            finally:
                self.listening = False
                self.recording = False
        
        if text:
            self.resultQueue.put(STTResult(text, audio_data, timestamp))
            self._notify_result()
        
        log('debug', 'listen_once_thread end')

    def listen_continuous(self):
        if self.stt_model is None:
            return
        self.listening = True
        threading.Thread(target=self._listen_continuous_thread, daemon=True).start()
                        
    def _listen_continuous_thread(self):
        backoff = 1
        while self.listening:
            try: 
                self._listen_continuous_loop()
            except Exception as e:
                self.recording = False
                log('error', 'An error occurred during speech recognition', e, traceback.format_exc())
                show_chat_message('error', 'Speech recognition error:', e)
                sleep(backoff)
                log('info', 'Attempting to restart speech recognition after failure')
                backoff *= 2

    def _run_transcription_worker(
        self,
        jobs: "queue.SimpleQueue[tuple[sr.AudioData, float, _StreamingUtterance | None, float] | None]",
    ) -> None:
        while (job := jobs.get()) is not None:
            audio_data, timestamp, utterance, frames_duration = job
            try:
                if utterance is None:
                    self._skip_vad_local.skip = True
                    try:
                        text = self._transcribe(audio_data)
                    finally:
                        self._skip_vad_local.skip = False
                else:
                    text = self._finish_streaming_transcription(utterance, frames_duration)
                if text:
                    self.resultQueue.put(STTResult(text, audio_data, timestamp))
                    self._notify_result()
            except Exception as error:
                log('error', 'Speech recognition worker error', error, traceback.format_exc())

    def _listen_continuous_loop(self):
        source: PCMInput = self._get_microphone()
        model = self.stt_model
        pending_streams: queue.SimpleQueue[_StreamingUtterance | None] | None = None
        utterance: _StreamingUtterance | None = None
        transcription_jobs: queue.SimpleQueue[tuple[sr.AudioData, float, _StreamingUtterance | None, float] | None] = queue.SimpleQueue()
        threading.Thread(
            target=self._run_transcription_worker,
            args=(transcription_jobs,),
            name="stt-transcribe",
            daemon=True,
        ).start()
        try:
            if isinstance(model, StreamingSTTModel):
                pending_streams = queue.SimpleQueue()
                # Match the microphone thread's lifetime, including during model initialization.
                threading.Thread(
                    target=_decode_streaming_utterances,
                    args=(model, pending_streams),
                    name="streaming-stt",
                    daemon=True,
                ).start()

            timestamp = time()
            frames: list[bytes] = []
            has_voice = False
            trailing_silent_chunks = 0
            keep_pre_chunks = max(1, int(0.1 * self.rate / self.frames_per_buffer))
            keep_tail_chunks = max(1, int(0.2 * self.rate / self.frames_per_buffer))
            min_active_chunks = int(0.5 * self.rate / self.frames_per_buffer)
            end_slice = max(1, int(self.phrase_end_pause * self.rate / self.frames_per_buffer))

            while self.listening:
                buffer = self._read_stream_buffer(source)
                if self.continuous_listening_paused or self.continuous_listening_paused_for_response:
                    self.recording = False
                    if utterance is not None:
                        utterance.cancel()
                        utterance = None
                    if frames:
                        frames.clear()
                    has_voice = False
                    trailing_silent_chunks = 0
                    timestamp = time()
                    continue
                if len(buffer) == 0:
                    break  # reached end of the stream

                frames.append(buffer)
                vad_score = self.vad(buffer)
                is_voice = vad_score >= self.vad_threshold
                if is_voice:
                    has_voice = True
                    trailing_silent_chunks = 0
                else:
                    trailing_silent_chunks += 1

                if utterance is not None:
                    utterance.accept_audio(buffer)
                elif pending_streams is not None and is_voice:
                    utterance = _StreamingUtterance()
                    utterance.accept_audio(b"".join(frames))
                    pending_streams.put(utterance)

                if len(frames) > min_active_chunks:
                    if not has_voice:
                        # no voice detected in the recording so far, keep only last 0.1s pre-roll
                        frames = frames[-keep_pre_chunks:]
                        trailing_silent_chunks = len(frames)
                        timestamp = time()
                        continue
                    else:
                        if not self.recording:
                            self.recording = True
                            self._notify_voice_start()
                        if trailing_silent_chunks >= end_slice:
                            frames_duration = len(frames) * self.frames_per_buffer / self.rate
                            # Trim excess trailing silence (keep ~200ms margin) for non-streaming STT
                            trim_count = max(0, trailing_silent_chunks - keep_tail_chunks)
                            trimmed_frames = frames[:-trim_count] if trim_count > 0 and trim_count < len(frames) else frames
                            audio_data = sr.AudioData(b"".join(trimmed_frames), self.rate, self.sample_width)
                            finished_utterance = utterance
                            utterance = None
                            frames = []
                            has_voice = False
                            trailing_silent_chunks = 0
                            self.recording = False
                            transcription_jobs.put((audio_data, timestamp, finished_utterance, frames_duration))
        finally:
            if utterance is not None:
                utterance.cancel()
            transcription_jobs.put(None)
            if pending_streams is not None:
                pending_streams.put(None)
            try:
                source.close()
            finally:
                self.recording = False

    def _read_stream_buffer(self, source: PCMInput) -> bytes:
        return source.read(self.frames_per_buffer)

    def _get_microphone(self) -> PCMInput:
        return PCMInput(self.input_device_name, samplerate=self.rate, blocksize=self.frames_per_buffer)

    @observe()
    def _transcribe(self, audio: sr.AudioData) -> str:
        log('debug', 'Transcribing audio...')
        if self.stt_model is None:
            raise ValueError('Speech recognition is disabled')
        
        audio_raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
        audio_length = len(audio_raw) / 2 / 16000
        if audio_length < 0.2:
            log('debug', 'skipping short audio')
            return ''
        if not getattr(self._skip_vad_local, "skip", False):
            if all(a < self.vad_threshold for a in self.vad.process_chunks(audio_raw)):
                log('debug', 'skipping audio without voice')
                return ''


        text = None
        start_time = time()
        
        try:
            text = self.stt_model.transcribe(audio)
        except LLMError as e:
            log('error', 'STT Error:', e)
            show_chat_message('error', 'STT Error:', str(e))
            return ''
        except Exception as e:
            log('error', 'STT Error:', e, traceback.format_exc())
            return ''

        return self._finalize_transcription(text, audio_length, time() - start_time)

    def _finish_streaming_transcription(self, utterance: _StreamingUtterance, audio_length: float) -> str:
        try:
            text, processing_time = utterance.finish()
        except Exception as error:
            log("error", "STT Error:", error, traceback.format_exc())
            show_chat_message("error", "STT Error:", str(error))
            return ""
        return self._finalize_transcription(text, audio_length, processing_time)

    def _finalize_transcription(self, text: str | None, audio_length: float, processing_time: float) -> str:
        log("debug", "Response time STT", processing_time)

        filter = ['', 'COVAS, give me a status update... and throw in something inspiring, would you?']
        if not text or text.strip() in filter:
            return ''
        
        if self.required_word and self.required_word.lower() not in text.lower():
            return ''

        log_stt_usage(
            "speech",
            stt_model=self.stt_model,
            latency_usage=LatencyUsageStats(response_ms=processing_time * 1000),
            audio_usage=AudioUsageStats(input_audio_duration_ms=audio_length * 1000),
            text_usage=TextUsageStats(output_chars=len(text)),
        )

        # print("transcription received", text)
        return text

    def pause_continuous_listening(self, pause: bool):
        self.continuous_listening_paused = pause

    def pause_continuous_listening_for_response(self, pause: bool):
        self.continuous_listening_paused_for_response = pause

# if __name__ == "__main__":
#     openai_audio = openai.OpenAI()

#     stt = STT(openai_client=openai_audio)

#     stt.listen_once_start()
#     sleep(5)
#     stt.listen_once_end()

#     stt.listen_continuous()

#     while True:
#         sleep(0.25)
#         while not stt.resultQueue.empty():
#             result = stt.resultQueue.get()
#             print(result)
