# Pendulum: code map

Personality workbench for GGUF LLMs. PySide6 desktop app, llama.cpp through `ctypes`.
This file says where things live. It does not explain the logic: read the code for that.

## Flow
1. **Load**: VRAM plan, `Engine.load`, lens, `Readout`, self-check, lexicons, saved state.
2. **Band**: per-layer metrics on neutral texts, then `detect_band`.
3. **Profile**: battery replies read by the lens, trait × layer matrix, radar.
4. **Lever**: contrastive persona direction per layer, 7-layer window, calibrated gain.
5. **Apply**: sum of the levers, guard (off by default; KL, then judge per mode), `llama_set_adapter_cvec`.
6. **Chat**: steered generation, live lens frame per token (heat strip, lens grid, iris, token explorer, embedding space).

## Root
| File | Role |
|---|---|
| `Pendulum.pyw` | GUI entry, script args, one instance per working folder (`ui/instance.py`), splash stages, first-start wizard, clean exit |
| `pendulum_cli.py` | Console entry without Qt (`cli/`): one-shot commands chained with `+`, `run FILE`, shell |
| `config.py` | Working folder, paths, `settings.json`, `setup_env()` (also lowers the GIL switch interval: the engine thread calls Python for every graph node) |
| `README.md`, `README_AGENTS.md`, `docs/` | README in plain words for people, dense one for models, full guide `docs/GUIDE.md`; `docs/screenshot.png` and `docs/layout_*.png` are 1920×1080 captures of saved layouts |
| `Dockerfile`, `docker-compose.yml` | Container (untested) |
| `requirements.txt` | Python dependencies |

## cli/ : command line (no Qt)
| File | Role |
|---|---|
| `grammar.py` | The one argparse grammar (both front ends), `+` chaining, shlex line split keeping backslashes, help |
| `app.py` | Global options, `--data-dir` before `config`, `DATA_DIR_ERROR` = exit 3, one-shot / `run FILE` / shell dispatch, exit codes |
| `commands.py` | Each command on `Session` (load recipe, lever / goal by id or name, DOSE checks, TRAIN wakes the goal, export `tag=True`), reload of `last_model` when a command needs a model |
| `headless.py` | `Headless(Session)`: coherence tests forced in memory (`coh_settings`), `use_gen` kept as in the GUI; `Runner`: one worker thread, Ctrl+C = stop event |
| `output.py` | Events to stderr (log, throttled progress, train steps), results to stdout, `--json` lines |
| `shell.py` | `cmd` REPL on the same grammar, silent when piped |

## engine/ : llama.cpp and weights
| File | Role |
|---|---|
| `llama.py` | `ctypes` bindings; picks the struct layout that matches the loaded llama.cpp (`pick_layout`) |
| `llamadist.py` | Find or download a llama.cpp build |
| `runtime.py` | `Engine`: load, tokenize, generate, residual capture, control vectors, live LoRA |
| `gpus.py` | Multi-GPU load planner (`llama-fit-params`), VRAM reserves |
| `ggufio.py` | GGUF parser on mmap, raw tensor access |
| `shards.py` | Extra GGUF files of a model (llama.cpp `--shard` / `--ple`): numbered files missing next to it (`missing`), automatic match under its folder by the split keys (`find`), choice per model (`pick`, `settings["shards"]`), plain refusal (`lacking`) |
| `dequant.py` | GPU dequantization, bit-exact vs gguf-py |
| `torchload.py` | Trainable torch copy of a GGUF (bf16 or quantized), training VRAM plan; `torch_arch`: an architecture name that extends a known one (qwen3vl → qwen3) is read as it, weights must fit exactly; `session.torch_ref` / `torch_agrees` then compare its predictions with llama.cpp before training |
| `qlinear.py` | `QuantLinear` / `QuantEmbedding`: frozen weights kept quantized |
| `stconvert.py` | Safetensors → GGUF conversion |
| `deltarule.py` | Qwen3.5 linear attention in closed form (`solve_triangular` instead of transformers' loop), set by `speed_up` on every torch copy |
| `mtmd.py` | Vision through llama.cpp `mtmd`, mmproj choice, device pick (GPU with most room, else CPU), `vision_bytes` kept free in the load plan |
| `images.py` | Image decoding with Pillow (`load_rgb`, `ImageError`), accepted extensions |
| `crashlog.py` | `native_crash.log` in the working folder: faulthandler, ggml abort message + last llama.cpp lines, steps before risky native calls |
| `chat.py` | Jinja chat template rendering |

## lens/ : Jacobian lens
| File | Role |
|---|---|
| `lens.py` | Lens index (local, HF cache, Hub), download, `Lens`, logit-lens fallback |
| `match.py` | Lens ↔ model matching by name and shape, model families (`family`: arch, layers without MTP, width) (pure Python) |
| `readout.py` | `Readout`: W_U + output head (final norm, or hyper-connection mixer over several residual streams: `head_kind`, `normed`), J transport, per-layer logits, `selfcheck()` |
| `vocab.py` | Word token masks, single-token variants |
| `workspace.py` | Per-layer metrics, `detect_band()` |
| `fit.py`, `fit_worker.py` | Lens training in a subprocess: transformers, or `torchload` + llama.cpp tokens (`own_loader`: Qwen3.5, or weights kept quantized) |

## persona/ : traits, levers, judge
| File | Role |
|---|---|
| `traits.json`, `traits.py` | Default and custom traits, per-model lexicons, `TraitScorer` |
| `profile.py` | Prompt battery, written or read profile, `summarize()` |
| `levers.py` | Persona direction extraction, calibration, guards (uniform / individual / quick / read) |
| `layout.py` | Lever layout: placement EARLY / BAND / AIM / ALL (every band layer), spread UNIFORM / SEP (`weights`), variants kept per lever (`stash`, `recall`), export suffix |
| `mix.py` | How several levers add up: SUM, DECOUPLED (dual directions), CAPPED (decoupled + per-layer cap), SUM · CLAMPED / DEC · CLAMPED (per-value cap, `clamps`), multipliers, overlap, before/after matrix, each lever's part of the push (`pressure`) |
| `coherence.py` | `Coherence` (test generations, surprise, read drop) and `Judge` (second model) |
| `target.py` | TARGET mode solver (doses from target values) |
| `goals.py` | Identity goals: questions, checks, dose search by reading |
| `optimize.py` | Learned goal lever (twin distillation: vector, LoRA or both) |
| `imagewords.py` | Image levers: words and directions read from images; images + words (`is_mixed`, `blend`) |
| `imagepairs.py` | Pairs of images (no Qt): matching by name, dates, damaged rows, usable pairs, and `Board` (two level columns with gaps, manual order, undo) |

## hypno/ : orchestration and files
| File | Role |
|---|---|
| `session.py` | `Session`: every operation the UI can ask (load, profile, levers, goals, chat, TRAIN, ALIGN) |
| `export.py` | Exports: control vector, baked GGUF, LoRA, launcher, LM Studio block |
| `lorafit.py` | Levers → rank-1 LoRA in closed form, fidelity |
| `space.py` | Embedding space data (no Qt): token cloud on the lever axes (`axis_stack`), live layer path (lens reading as expected position per layer), with / without levers pass for one reply token (`compare`), each layer's top words (`tops`), model position from the profiles (`model`), closest words over every lever (`near`); with a word map every vector gets 3 more coords (signed squares of the map), positions on the map = weighted medoid of the top words (`spots`), `near` on true map coords, `regions` (k-means of the map, named by the words closest to each centre, cached per map) and `poles` (medoid of each lever's 40 top / bottom words), cloud size and region count from the settings, one `Axes` object per lever set and map (read once per call), `build_map` (keeps a rough map while the GPU is still full, frees torch VRAM after) |
| `wordmap.py` | Word map (no Qt): UMAP in torch of the output words (cosine kNN, fuzzy graph, attraction + negative sampling), every readable word on the GPU in fp16 (chunk shrunk before giving up), else 40k on the CPU flagged rough (`full`), every other token placed next to its closest ones, cached as `wordmap.npz` in the model's profile folder |
| `livelens.py` | `LiveLens`: what the lens grid needs per token (top 10 per layer, English by cosine, projection on unmeasured levers) |
| `lorakeys.py` | LoRA layer name styles (pure Python) |
| `catalog.py` | Model scan (GGUF and safetensors sources) |
| `buildtrace.py` | `BuildTrace`: the TRACE entry of a lever build (replies, images, skipped files, error), fed by `Session.extract_lever` |
| `transfer.py` | Goal trainings of other models of the same family: what can be reused (`offers`), reading it (`read_lever`) |
| `modelkey.py` | Which profile folder belongs to which model file: name + size, plus a content fingerprint when two models share them (`model.json` in the folder) |
| `presets.py` | Presets files |
| `layerset.py` | Layer lists as text (`L3–L5, L9`) and the export suffix (`_L3-5_9off`) |
| `history.py` | Chat reply log |
| `assets.py` | Inventory of the working folder |

## ui/ : window
| File | Role |
|---|---|
| `window.py` | `MainWindow`: event wiring, TO DO dispatch, lever intent, chat, prefs |
| `widgets.py` | Most widgets: `LeverTable`, `ChatPanel`, `ModelDrawer`, dialogs (settings, trait, export), header |
| `worker.py` | Engine thread (`Worker`), light lane, VRAM `Planner` |
| `plan.py` | TO DO list model (`Plan`, `Eta`), no Qt |
| `todo.py` | TO DO panel |
| `iris.py`, `evahud.py` | Persona iris (off-screen moderngl) and its NERV 2D overlay |
| `status.py` | STATUS panel: the iris stage chain, title, clock and progress bars as plain Qt widgets (`StatusBox`, fed by `MainWindow.update_hud`, hidden by default) |
| `card.py` | IRIS CARD panel (`CardBox`, hidden by default): the card of the iris as a text document on a fixed grid: `poles` (`typed` on hover), `slots` (one line each, always there, `gauges` those with a gauge drawn from `scales`), `words` (two columns of `cardtext.LINES` lines), then the other rows; a card without `slots` just lists its rows. Fed by `IrisView.cardChanged` (`card_now` is the only source of the card, also for the iris itself); while the panel is shown the iris draws no card (`set_card_out`, from `on_dock_change`) |
| `scope.py` | LEVER SCOPE panel (`ScopeView`, hidden by default): one oscilloscope trace per lever, layers top to bottom, agitation = strength of the effect at that layer, drift = its sign; `plan` (no Qt) picks the columns: active levers ranked by push, effect = current profile `delta` minus the baseline one (push when not measured), then the other traits furthest from neutral with their baseline `delta` (marked AUTO) to fill the panel; nothing read during a reply (`set_busy` only lowers the fps); options in `prefs["scope_*"]` (SETTINGS → STYLE · SYNC DISPLAY, also right-click; `opts_from` / `prefs_from`, old `ui.json["scope"]` read once by `legacy`): look, column size in % (as many as fit, stretched to the width), push in the bands, sign as drift, glow, theme colours; name in the lane beside its band (`lane_x`); only tooltip = the `?` chip top right (`HELP` in plain words, hover or click as in the iris, `evahud.help_html` in EVA mode), background baked (`eva.bake`), traces drawn by numpy into `sync.polyline`; fed by `MainWindow.feed_scope` |
| `sync.py` | INTENT / APPLIED / MEASURED sync views; `SyncBand(part=…)` draws one of the three sync panels, `SyncGroup` feeds them together; `SyncView.set_theme` per panel (`prefs["sync_theme_info" / "_sine" / "_graph"]`, SETTINGS; old `sync_theme` read as their default): waves in theme colours (`theme_waves`, kept apart by `wave_gap`), SYNC GRAPH ramp (`theme_ramp`) and + / − lines (`theme_signs`), SYNCHRO RATIO trend arrow |
| `judge.py` | JUDGE panel (OFF by default / MANUAL / AUTO, view and config) |
| `mults.py` | STRENGTH × row: one signed multiplier for every lever (`ScaleSlider`, clickable scale) |
| `mixview.py` | Mixing modes (labels, tips) and the WHAT THE LEVERS SHARE dialog (lever list, pairs with a verdict and the DECOUPLED/SUM push, words) |
| `widgets.py` → `WorkspaceChart` | WORKSPACE panel: persistence bars, output line, PUSH strip (applied push per layer as a share of the residual norm, `Session.push_info`; a hovered lever shows its own, `shape` at +1 when not applied), one-line readout on top, click / press-and-slide to cut the levers on layers, right-click presets |
| `lensgrid.py` | LENS GRID panel (drawn columns, token strips and layer gutter kept as images: `render_col`, `col_key`): layers × tokens (tokens above and below), hover card (Shift freezes it), lever tint, pinned token, layer strip (`LayerStrip`: numbered buttons, press-and-slide painting; picked layers are read live through `Session.chat(pick=)`), WORKSPACE ONLY switches the outside ones |
| `tokens.py` | TOKEN EXPLORER panel (`TokenBox`): PROFILE (`Session.token_rows`, from the per-profile distributions `Session.pmeans`, vs neutral text) or LIVE (`frame["tokens"]`, band reading per token from `Readout.frame_extra`); a picked word is followed everywhere (`MainWindow.follow_token`: lens grid pin, dialogue marks, iris mark, lever mark; `Session.token_follow` / `token_info`, its per-layer curve from `follow_ids` in the live frames) |
| `space.py` | EMBEDDING SPACE panel (`SpaceBox`, `SpaceView`, hidden by default): 3D cloud with three levers as axes, steering arrow, reply trail, layer path of the selected token, COMPARE on demand (`Session.space_compare`, SPLIT PER LAYER strip), axes as a blend along a lever order (`set_u`, slider, ▶), AUTO (one toggle: from the reply every 4 tokens while it is written, slider at the start; from the model after a new profile or measure, slider kept; the info box says REPLY / NOW / MODEL) on the levers furthest from neutral, MODEL / NOW / NEUTRAL markers (`Session.space_model`), close words on double-click (`Session.space_near`), HUD (lever frieze, axes, model coordinates), chips as the iris (RESET, CENTER, ROTATE, TRACK: center on the model, bring its close words, keep it centered), REPLY marker, eased transitions (`M_goal`, `goal`, `animate`), still background kept as an image (`draw_back`), cloud rasterized by numpy (`paint_points`); camera and mouse as the iris; cloud asked by `MainWindow.want_space` when shown; MAP toggle (`set_map`, `map_live`, `view_scale`): glides to the word map, axis lists and AUTO replaced by COLOUR (`c_color`, `color_tid`, `point_rgb`), lever poles and region names drawn in the cached background (`draw_poles`, `draw_regions`, labels kept apart by `reserved`), map drawn once per model by the `space_map` job (`Session.space_map`); per token kept light: axis / COLOUR lists keep their items (`combo_key`), picks and colours applied once (`held`, `flush`), trail vectors and shapes kept (`trail_pts`, `trail_shapes`), per-paint memo on camera + axes (`memo`, `geo_key`), HUD and chips replayed (`hud_plan`, `chip_plan`); compact HUD and icon-only chips under 700 x 450 px (`small`, `nav_font`) |
| `layerchart.py` | Per-layer probability chart of a followed word (`draw_chart`, `LayerChart` with the layer under the pointer), drawn in the TOKEN EXPLORER card or in IRIS CARD when that panel is shown (`CardBox.set_token`) |
| `goals.py` | GOALS dialog |
| `models.py` | MODELS window |
| `widgets.py` → `PlanView` | VRAM PLAN: bars and table of the planned memory, both fed by `table()` |
| `cardtext.py` | Words, poles and missing words of a lever card, shared by the iris, the lever table and the panel (no Qt) |
| `docktree.py` | Tree of panels inside a slot: find, place, remove, tidy, names, extents (no Qt) |
| `imagelist.py` | `ImageList`: image grid of one side of a lever (drag to reorder, pair numbers, lit pair) |
| `dock.py`, `snap.py` | Panels layout: three rows, two side columns, extra windows (`PanelWindow`: top-level windows of their own, not owned by the main one), floating panels (move, stack, hide, drop on an empty row or column, reset), host-aware PANELS menu, splitter snapping; saved layouts live in `window.py` (`layout_menu`, export / import as .json) |
| `windows.py` | WINDOWS panel (`WindowsBox`, main window only: `main_only` in the dock defs): one button per extra window slot W2-W4 (lit shown, dim hidden, dashed + empty), click opens / hides / shows, right-click renames; fed by `Dock.slot_state`, acts through `Dock.show_window` / `hide_window` / `name_window` (names and hidden state saved in the dock dump, so in layouts; `is_shown` = seen on screen, `own_shown` = the panel's own state, used for saves and row boxes so a hidden window keeps its panels) |
| `layoutstore.py` | Saved layouts, one `.json` each in `<working folder>/layouts` (file name = name shown); `MainWindow.layouts` moves the old `ui.json["layouts"]` there once (`layouts_moved`, the ui.json copy is kept for older versions) |
| `presets.py`, `history.py`, `trace.py`, `assets.py`, `active.py` | Dialogs: presets, history, trace, assets, active levers |
| `wizard.py` | First-start assistant |
| `workfolder.py` | Startup dialog when the working folder cannot be reached |
| `theme.py`, `eva.py` | Styles, accents (`ACCENTS`, `COOLS`, tinted grounds `GROUNDS`), + / − colours `PLUS` / `MINUS` apart from the chrome (`signs`: the redder of the two is always −), NERV drawing primitives |
| `frame.py` | Frameless window helpers |
| `splash.py` | Startup splash: no-activate tool window on the saved geom's screen, saved theme read from `ui.json` (never written), named `STAGES`; repaints from a background import thread, a main-thread import hook and an event filter during `MainWindow(stage=…)` and `show()` |
| `instance.py` | One Pendulum per working folder: named shared memory holding the PID (gone with the process), native message box + main window brought forward, or "start anyway"; scripts and offscreen runs only warn |
| `icon.py`, `qtlog.py` | Drawn icon, Qt error log |
| `shutdown.py` | Shutdown at the end of the list |
| `sfx.py` | Sound playback front |

## audio/ and core/
| File | Role |
|---|---|
| `audio/dsp.py`, `bank.py` | Synthesis and the sound bank |
| `audio/mixer.py`, `winout.py` | Mixer thread, winmm output (Windows only) |
| `core/jmath.py` | Math kept from J-Wash, unused so far |

## Working folder (gitignored)
`data/` by default: `settings.json`, `ui.json`, `goals.json`, `custom_traits.json`, `trait_overrides.json`, `profiles/<model>/`, `exports/`, `lenses/`, `presets/`, `cache/`.

## Pitfalls
- **Layer count**: `llama_model_n_layer` already excludes MTP/nextn layers.
- **Final norm**: γ is already shifted by the converter (Qwen3.5, Gemma); `selfcheck` verifies.
- **`cb_eval`**: called for every graph node, must return at once when nothing is captured.
- **OpenMP**: torch and ggml load two runtimes, hence `KMP_DUPLICATE_LIB_OK=TRUE`.
- **GIL**: UI and engine share the interpreter; heavy Python in the UI slows generation.
- **No OpenGL surface in the window**: the iris is rendered off screen, then drawn as raster.
- **Threads**: event payloads are shared with the engine thread, `deepcopy` on reception.
- **Persistence**: every save goes through `config.writing` / `config.write_json` (own tmp file, then `config.swap`, which retries while Windows holds the file); `np.load` inside a `with`. Settings are changed only through `config.change_settings` (`Session.change_settings`, `MainWindow.keep_setting`): read, change and write under `config.WRITE_LOCK`, from what is on disk. `Session.persist` has its own lock.
- **Model families** (`match.family`): sources for TRAIN and TRAIN A LENS, shared lens (`settings` `lens_family`), reusable trainings. `match.choose` is the only automatic lens choice (window and session): own lens, family lens, best name match. `torchload.mismatch` checks the real shapes before training on another model.
- **Goal levers**: `Session.teach` makes or reuses the teaching answers, `Session.settle_goal` measures on the loaded model whatever made the lever (TRAIN, TRAIN ON, REUSE); `lever["transferred"]` says where it comes from.
- **Saved state per lens**: `Session.swap_lens_state` moves `LENS_FILES` to `lens_<name>` inside the profile when the lens changes, and brings them back.
- **Groups of levers**: always through `Session.ready_levers` (one by one: `ready_lever` builds, places and calibrates, `untouched` puts a lever back as it was if it fails, `let_go` frees what the error holds). `misplaced` remembers a failed placement so that moving a slider does not retry it. `layout.step_back` undoes a layout change and keeps the finished variants.
- **No measurable lever**: `TraitScorer.ids` can be empty; `profile.grid` and `_axis_best` handle it.
- **`levers.VERSION`**: bump it when the extraction algorithm changes.
- **Sliders**: they carry the user's intent, events never rewrite them; `applied` is informative.
- **Lenses**: same shape does not mean valid; only name matches are picked automatically.
- **Strength ×**: `lever_mult.all` is the only multiplier read (`Session.mix_settings`), −3 to +3; the old per-kind keys are ignored.
- **Mixing**: every lever sum goes through `levers.combine` → `mix.py`; `mix.within` (set during `_apply_levers` only) names the levers decoupled together and gives the doses the CAPPED factors are computed from.
- **Mix mode**: changed through the TO DO list (`mix` operation), so exports planned after it use it.
- **Lever layout**: `Session.layout` (per model, `state.json` `lever_layout`; new models take `settings` `lever_place` / `lever_weight`). Each lever stores every extracted layer's direction and keeps one calibrated variant per layout (`variants`); `Session.lever_variant` recalls it, or picks the layers (`place_layers`; AIM = `aim_search`: windows of the band pushed at the same KL and read on the quick profile, best `moved − 0.5 × others` kept in `lever["aim"]`, shared by both spreads; levers without words are read through their own direction in their replies, `direction_read`; an interrupted search resumes from `lever["aim_work"]`; only active levers are placed when the layout changes, the others at first use) and calibrates (old 7-layer levers are extracted again for BAND). `unit_vectors` scales by the active layers and `weights`. Changed through the TO DO `layout` operation (WORKSPACE switches); written in reply configs, traces, export manifest and name (`_band_sep`); presets get a note.
- **Layer cut**: `Session.layer_off` (per model, `state.json`) is the WORKSPACE selection; `settings["layer_mask"]` follows the panel being shown (`MainWindow.sync_layer_mask`), `Session.layers_off()` is what applies. It reaches the vectors only through `MX.within(active, off)` (during `_apply_levers` / `lever_vectors`), so lens, read gains and calibration stay on every layer. Changed through the TO DO `layers` operation; written in reply configs, traces (`layers_off`), export manifest and name; presets only get a `note`. Trained LoRA adapters are not cut.
- **Mix state**: `Session.mix_state()` (mode + STRENGTH ×) goes into `pendulum.json`, presets and the reply history; `MainWindow.use_mix_state` sets them back; `export.with_mix` adds `_sum_x2` to export names when `export_mix_tag` is on.
- **Image levers**: an `images_*` entry is a file name in the lever's folder or an absolute path (images kept in place, `store_images(link=True)`). `image_mix` (share of the images, 0 to 1) makes it an images + words lever (`Session.mixed_extract`); `image_auto` lists the fields filled from the images. `imagewords.EDITS` says which kind an edit may turn a lever into (never one that drops a part): greyed tabs in `TraitDialog`, refused again in `Session.update_trait` (an edit can wait in TO DO). A bad image raises `ImageError` and is skipped (`Session.read_image`).
- **Image pairs**: `image_pairs` = rows `[plus entry or null, minus entry or null]` next to the `images_*` lists; absent = groups. Pairs go by name of entry, never by position: always read them through `imagewords.pair_paths` (cleaned by `imagepairs.clean_rows`), and `usable` drops an incomplete pair whole, even when a saved reading of the missing file exists. `extract_pairs` (each difference weighted by its size in each layer, never brought to the same length: that blows up the noise of the small ones) is separate from `extract`, which groups still use. In the dialog both `ImageList` show the same `Board`.
- **mtmd**: only `mtmd_bitmap_init` takes the images (raw RGB); the `mtmd_helper_bitmap_init_*` signatures change between llama.cpp builds and a wrong one reads garbage memory.
- **Working folder**: never fall back to another folder silently (`config.DATA_DIR_ERROR` → `ui/workfolder.py`).
- **Iris**: shows the active levers only (`MainWindow.iris_keep`), the default ones when none is active; its indices are those of `iris.state["traits"]`, not `snap["traits"]`.
- **Waiting jobs**: a load emits `state_preview` (the saved sliders of that model, read from disk) right after the unload; a new lever gets a provisional row (`MainWindow.fresh`) until `add_trait` has run, and its `build` is planned with it.
- **Chat scroll**: every change of the dialogue's document goes through `ChatPanel.steady()` (stays at the end when `follow`, else keeps the place); only the user's scrolling, a new message, RETRY or another conversation changes `follow`.
- **VRAM plan reuse**: each plan runs `llama-fit-params` twice or more (`engine/gpus.py` `fit`); LOAD takes the model drawer's plan (`MainWindow.ready_plan` → `Session.load(ready=)` → `reuse_plan`) when it was made with no model loaded and its key (model, context, lens, options, mmproj, free VRAM in GB) still matches, else plans again and says why in the RUN LOG.
- **Load preview**: `state_preview` (levers, dialogue, system prompt) comes from `Session.peek_state`; when the model is there, `MainWindow.show_saved_chat` leaves the dialogue alone if it is the one previewed, so what was done meanwhile stays on screen.
- **Value kept by EDIT**: `update_trait` returns it as `kept`, the build that follows passes it to `Session.build_all(values=)`, which sets it before its only `apply_levers`; `MainWindow.show_kept` keeps the slider in place, `reconcile_levers` puts it right if the build fails.
- **TRACE scroll**: every update of an event is a new dict, compare them with `trace.same` (by `id`). `show_entry` follows the end of a build only when `follow`, else puts the top paragraph back (`place` / `back_to`). Only the user's scrolling changes `follow`: `TraceText` marks the scrolls Qt does on a resize or on the first show.
- **Live events**: `buildtrace.LiveTrace` (used with `with`) updates one TRACE event by `id` and always ends it (done, stopped, failed); `Session.ask_goal` wraps every goal check, `optimize_goal` and `reuse_goal` the trainings.
- **Errors**: a traceback travels with its event (`trace` in `error`, `light`, `log`, `planned`) up to `LogView.add`, which also takes the one being handled for an `error` line. `errtext.where` (no Qt) sums it up by its first cause; `errors.py` holds `Catcher` (`sys.excepthook` and `threading.excepthook` → RUN LOG) and `ErrorDialog`.
- **Words of a lever**: `reads_as` / `reads_as_minus` stay raw strings (saved, traced, exported). Every lever payload adds `words_plus` / `words_minus` through `Session.shown_words`: [shown, token] pairs read again with their ids, translated by `Session.translate`, cached in `word_cache` until the lever or the model changes.
- **AIM bases**: `Session.aim_bases` holds what AIM compares its windows to; it is only valid for the same `self.reference` object, which every change of model, lens or traits replaces. An interrupted search (`aim_work`) is resumed only when `aim_where` is the same.
- **Keys**: `MainWindow.shortcut_key` holds the shortcuts; floating and extra windows forward their unhandled keys to it.
- **CLI**: never imports Qt; coherence tests off unless `--calibrate` / `--guard` / `--judge` (only `Headless.coh_settings`, never settings.json); no lock with a GUI on the same working folder; `ui.json` never written.
- **First-launch test defaults**: `config.DEFAULTS["coherence"]` and `persona/coherence.py` `EXTRA_DEFAULTS` (checks off, read mode, 1 question); `with_defaults` gives them to any older folder that lacks a key. The splash falls back to the default accent / style (`splash.apply_theme`): change both together.
- **Extra windows**: a hidden `PanelWindow` keeps its panels (`own_shown`), its heights (`w.heights`, taken in `hide_window`, put back by `settle_window` once shown) and its stack sizes; from another window's PANELS menu its panels read `parked` (`parked_in`), a click shows that window. `close_window` is the only thing that empties one (REMOVE WINDOW n, RESET, loading a layout). They are not children of the main window: `MainWindow.restyle` walks `dock.windows` itself, and `host_at` asks the real z-order (`frame.front_first`).
- **Panels**: every panel belongs to `Dock`; hidden state is the widget's own `isHidden()`, never `isVisible()`.
- **Row widths**: `Dock.fit_mins` scales the minimum widths of a row to the screen (handles included) after every visibility change, else Qt widens the window past the screen.
- **Row heights**: `MainWindow.row_h` + `apply_rows`; the middle row keeps its height, the two others share the rest.
- **PANELS menu**: opened by the header button it stays open (`Dock.menu(keep=True)`); an entry that needs the menu closed (dialogs, new window, layouts) goes through `StayMenu.redo`, which reopens it at the same place, LAYOUTS unfolded when it came from there. The right-click menus still close.
- **Stacks**: a slot is a tree of panels (`docktree.py`): its root is vertical, each nested list turns the other way, and `settle` tidies it after every change. One splitter per node, keyed by `docktree.name` (`Dock.stacks`, `Dock.nodes`). `effect` decides what a drop does, `drop_rect` (the highlight) and `drop` both follow it; `fits` refuses a drop whose minimum heights do not fit the screen. Sizes are kept per node in `stack_h` (a hidden panel keeps its last one) and only set through `share`, in real pixels: with a total above the room, `QSplitter.setSizes` shrinks by leftover stretch factors. `push_min` spreads the minimum widths inside a slot. Saved layouts keep `rows` flat (older versions crash on nested lists) and the trees under `trees`.
- **Dock hosts**: a row belongs to the main window or to a `PanelWindow` (`host_of`); columns (`Dock.cols`) are vertical splitters of the main window: one slot per panel above another, a slot may hold panels side by side as `[[a, b]]` (vertical root holding one horizontal node, `docktree.settle_col`, `Dock.settled`); the 16 px top and bottom edges of such a slot (`out-top` / `out-bottom`) make a new slot.
- **llama.cpp ABI**: a new field in `llama_model_params` / `llama_context_params` needs a new layout in `MODEL_LAYOUTS` / `CONTEXT_LAYOUTS`; every layout keeps a 128-byte tail so a larger struct returned by value cannot overflow.
- **Export name**: the model tag is added when the export runs (`export(tag=True)`), not when the dialog closes.
- **Steering**: everything goes through `Engine.set_steering(dict)`, LoRA included (`LORA` key).
- **Extra files**: they travel in the plan (`plan["shards"]`, set by `plan_load`, also given to `llama-fit-params`), `Engine.load` reads them from there (`_open` → `llama_model_load_from_splits`), so a reload keeps them; `info["shards"]` feeds the export launcher. A GGUF whose `split.no` is not 0 is never listed as a model (`catalog.scan`). Vocabulary-only loads need them too (`load_vocab(shards=)`).
- **Residual streams**: `Engine.load` finds the residual node and its width by decoding one token (`_probe`: `l_out`, else `l_last`; `res_node`, `res_width`, `streams`). Captures are always full width (`streams` × `n_embd`). Reading goes through `Readout.normed` (final norm, or the hyper-connection head `output_hc_*` when there are several streams; a plain `n_embd` vector is read as the same vector on every stream). Directions, norms and dot products use the stream mean (`Engine.fold` / `Readout.fold`): a control vector is added to every stream alike. Several streams = logit lens only (`Session.load`). A model with neither head is refused before loading (`summary["head"]`).
- **llama-server**: `--control-vector-scaled FILE:STRENGTH` splits on `:`, so no absolute Windows path.
- **Word directions**: J-lens word directions make the model name the word; levers use persona directions.
- **Working folder**: read once at import of `config`; `ui.json` is not written in script mode.
