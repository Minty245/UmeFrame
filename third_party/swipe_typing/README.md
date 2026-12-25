# Swiped words for the surface keyboard

- `swipe-model.bin` ([youcoded/swipe-typing](https://huggingface.co/youcoded/swipe-typing), 2026, unchanged): a small network that
  turns a finger's path over the keys into letters. MIT, Copyright 2026 Destin Moss: `LICENSE`. "Models trained and released by
  Destin Moss via youcoded.ai, 2026." SHA-256 `941272a7017229a73e07d1c0bd766757e739174db3a42fb622c26256b8c46110`.
- It was trained on [FUTO's public swipes](https://huggingface.co/datasets/futo-org/swipe.futo.org) (MIT, Copyright 2025 FUTO:
  `FUTO-SWIPE-DATA-LICENSE.txt`) and synthetic ones. It contains no FUTO model or code.
- `src/backends/umetrack/swipe_words.cpp` runs it and finds the word; it follows the engine of
  [Swipe Keyboard](https://github.com/itsdestin/swipe-keyboard) (`engine/`, MIT, same author), cut down and changed to fit here.

The words come from the autocorrect list in `third_party/symspell`.
