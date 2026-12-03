# AudioSamples Roadmap

Planned work. The order may change, and there is no guarantee items are worked on in the order listed.

## API stability

Within a major version, changes are additive, with deprecations rather than silent breakage. Output changes that fix a bug are recorded in the changelog.

Quality criteria for every release:

- Every public API is documented, with examples and notes on edge cases.
- Unit, integration and documentation tests cover every feature, and CI runs the feature matrix.
- Examples are runnable and self-verifying.

## Error handling

- Check that every error case is covered by the most specific error type, and that each message and diagnostic says what went wrong and how to fix it.

## Plotting and DSP overlays

Plotting is in its own crate, `audio_samples_plotting`.

- Tidy up and expand the plotting and DSP overlay features: more examples, better documentation, and a more intuitive API.
- Improve the `html_view` crate and its integration with `audio_samples`: live plotting, interactive controls for adjusting DSP parameters and hearing the effect in real time, and richer views of audio features and processing results.

## Educational content

The explain API and the learning guide (`audio_samples::educational`, `audio_samples::guide`, the mdBook) are done. Still planned:

- Short videos (`manim`), interactive notebooks and courses built on the plotting and DSP overlay features and `audio_samples_python`.

## ML integration

- `audio_samples_python` implements the array protocol and the DLPack protocol. The Rust crate does not implement DLPack yet; adding it would ease integration with machine learning frameworks that support it, such as `candle`, `ort` and `tch`.

## General extensions

- Integrate the binaural spectrograms that the `spectrograms` crate now provides.
