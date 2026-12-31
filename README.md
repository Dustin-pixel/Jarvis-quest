# Jarvis for the Quest

A voice assistant that runs in the Meta Quest browser, with no PC. Say "Hey Jarvis", or press Talk. Press Enter my room and he appears as glowing lights in your real room.

Listening, speech recognition and his voice all run on the headset. Only the words you say go to Anthropic, to get an answer.

## Put it online

1. In this repository on GitHub, open Settings, then Pages.
2. Under Branch, choose `main` and `/ (root)`, then Save.
3. After a minute or two, the page is at (capital J matters) `https://YOUR-NAME.github.io/Jarvis-quest/`.

## Use it

1. Open that address in the Quest's browser and bookmark it.
2. Paste an API key from the [Claude Console](https://platform.claude.com/settings/keys). Make one just for this, with a low spending limit.
3. Press Start and allow the microphone. The first time, he downloads about 200 MB. He keeps it in the headset after that.

In your room, point and pinch (or pull the trigger) to press buttons, and grab the lights to move them. The thumbstick changes their size.

## Good to know

- Your key is never in these files. It's kept in the headset's browser. Any other page published at the same `YOUR-NAME.github.io` address could read it, so don't put pages you don't trust there.
- Reminders only sound while the page is open. Missed ones are read out next time.
- He can't open Quest or PC apps, play music, or run smart home devices from here.
- Notes, phrases and reminders are kept in the headset's browser. Clearing its data clears them.

## Files

- `index.html`: the page, including his personality (`JARVIS`) and abilities (`TOOLS`).
- `lib/speech.js`, `lib/worker.js`: hearing and speaking.
- `models/`: the speech models. See `LICENSES.md`. Some allow non-commercial use only.
