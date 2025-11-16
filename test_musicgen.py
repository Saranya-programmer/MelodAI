from transformers import AutoProcessor, MusicgenForConditionalGeneration
import soundfile as sf

print("Loading MusicGen model...")
processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

inputs = processor(
    text=["happy upbeat music with piano and drums"],
    padding=True,
    return_tensors="pt"
)

print("Generating music...")
audio_values = model.generate(**inputs, max_new_tokens=256)

sf.write("output.wav", audio_values[0, 0].numpy(), samplerate=32000)

print("Music generated successfully! Saved as output.wav")
