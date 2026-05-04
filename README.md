Large language models (LLMs) are increasingly utilized in therapy-adjacent contexts where
users treat chatbots as informal therapists. While LLMs produce confident outputs, they’re
susceptible to miscalibration, particularly in psychologically ambiguous reasoning contexts; This
raises serious safety concerns. This thesis investigates whether a portable, Raspberry Pi based
embodied system can detect cognitive distortion reasoning patterns in real time spoken dialogue
and provide immediate feedback accordingly. The system captures speech through a microphone
array, segments an utterance with voice activity detention, transcribes it with Whisper, extracts
notable linguistic features using spaCy and rule-based patterns, and finally classifies possible
distortions with an LLM-backed pipeline. Upon speech detection, the robot can offer feedback
and log the event to SQLite. The result of this project is a working end-to-end research prototype
for studying real-time reflective feedback .
