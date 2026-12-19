import shutil
import wave
from collections import Counter
from pathlib import Path

import kagglehub
import soundfile as sf

# Use the already-downloaded Kaggle copy if it is in the project folder; otherwise CREMA-D/.
_KAGGLE_DIR = Path("crema-d-emotional-multimodal-dataset/versions/1/content/CREMA-D")
DATA_DIR = _KAGGLE_DIR if _KAGGLE_DIR.exists() else Path("CREMA-D")
RAW_DIR = DATA_DIR / "AudioWAV"
PROCESSED_DIR = DATA_DIR / "AudioWavProcessed"


class WavesPreProcessing():
    def __init__(self):
        if not RAW_DIR.exists():
            WavesPreProcessing.downloadDataset()
        WavesPreProcessing.paddingWaves()

    #### Download the dataset and copy its WAV folder to CREMA-D/AudioWAV
    @staticmethod
    def downloadDataset():
        # kagglehub downloads into its own cache folder, not into the project.
        path = kagglehub.dataset_download("orvile/crema-d-emotional-multimodal-dataset")
        print("Path to dataset files:", path)

        source = next(Path(path).rglob("AudioWAV"), None)
        if source is None:
            raise FileNotFoundError(f"No AudioWAV folder found in {path}")
        shutil.copytree(source, RAW_DIR)
        print(f"Copied {source} -> {RAW_DIR}")

    #### Calculate the audio duration from the frames
    @staticmethod
    def getWavDuration(audio_file):
        with wave.open(str(audio_file), "rb") as audio:
            return audio.getnframes() / audio.getframerate()

    #### Get the max time of audio signals file
    @staticmethod
    def getMaxWaveDuration(audio_dir=RAW_DIR):
        max_duration = -1.0
        longest_file = None

        for audio_file in audio_dir.glob("*.wav"):
            duration = WavesPreProcessing.getWavDuration(audio_file)
            if duration > max_duration:
                max_duration = duration
                longest_file = audio_file

        if longest_file is None:
            print(f"No WAV files found in {audio_dir}")
        else:
            print(f"Longest audio: {longest_file.name}")
            print(f"Duration: {max_duration:.2f} seconds")

    #### Get the frequency of every audio interval
    @staticmethod
    def getIntervalCounts(audio_dir=RAW_DIR):
        interval_counts = Counter()
        total_audios = 0

        for audio_file in audio_dir.glob("*.wav"):
            duration = WavesPreProcessing.getWavDuration(audio_file)
            interval_counts[int(duration)] += 1
            total_audios += 1

        print(f"Total audios: {total_audios}")
        for seconds, count in sorted(interval_counts.items()):
            print(f"{seconds}-{seconds + 1} seconds: {count} audios")

    #### Padding any wav less than 3 seconds and truncating any wav more than 3 seconds
    @staticmethod
    def paddingWaves(source_dir=RAW_DIR, output_dir=PROCESSED_DIR):
        output_dir.mkdir(parents=True, exist_ok=True)
        processed = 0
        truncated = 0
        padded = 0
        skipped = 0

        for audio_file in source_dir.glob("*.wav"):
            output_file = output_dir / audio_file.name
            if output_file.exists():
                skipped += 1
                continue

            with wave.open(str(audio_file), "rb") as audio:
                three_sec_frames = 3 * audio.getframerate()
                if audio.getnframes() > three_sec_frames:
                    with open(output_file, "xb") as output_stream:
                        with wave.open(output_stream, "wb") as output_audio:
                            output_audio.setparams(audio.getparams())
                            output_audio.writeframes(audio.readframes(three_sec_frames))
                    truncated += 1
                elif audio.getnframes() < three_sec_frames:
                    missing_frames = three_sec_frames - audio.getnframes()
                    silence_byte = b"\x80" if audio.getsampwidth() == 1 else b"\x00"
                    silence = silence_byte * missing_frames * audio.getnchannels() * audio.getsampwidth()
                    with open(output_file, "xb") as output_stream:
                        with wave.open(output_stream, "wb") as output_audio:
                            output_audio.setparams(audio.getparams())
                            output_audio.writeframes(audio.readframes(audio.getnframes()) + silence)
                    padded += 1
                else:
                    with open(audio_file, "rb") as input_stream, open(output_file, "xb") as output_stream:
                        shutil.copyfileobj(input_stream, output_stream)
            processed += 1

        print(f"Saved: {processed} files ({truncated} truncated, {padded} padded)")
        print(f"Skipped existing files: {skipped}")
        print(f"Output folder: {output_dir}")

    #### Detect the number of channels of the audio signals
    @staticmethod
    def getNumberOfChannels(audio_dir=PROCESSED_DIR):
        files = sorted(audio_dir.rglob("*.wav"))

        channel_counts = Counter()
        sample_rate_counts = Counter()
        multichannel_files = []
        errors = []

        for file in files:
            try:
                info = sf.info(str(file))  # Reads file metadata without loading the audio
                channel_counts[info.channels] += 1
                sample_rate_counts[info.samplerate] += 1

                if info.channels > 1:
                    multichannel_files.append((file, info.channels))
            except Exception as e:
                errors.append((file, str(e)))

        print(f"Total WAV files: {len(files)}")
        print("Files by original channel count:", dict(sorted(channel_counts.items())))
        print("Files by sample rate:", dict(sorted(sample_rate_counts.items())))
        print(f"Files with multiple channels: {len(multichannel_files)}")

        for file, channels in multichannel_files[:20]:
            print(f"  {file}: {channels} channels")

        if len(multichannel_files) > 20:
            print(f"  ...and {len(multichannel_files) - 20} more")

        if errors:
            print(f"\nFiles that could not be read: {len(errors)}")
            for file, error in errors[:10]:
                print(f"  {file}: {error}")
