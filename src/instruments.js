// General MIDI instruments, grouped by family. `program` is the GM number that
// gets written into the MIDI file; `file` is the FluidR3_GM sample set.
// `sustain` families hold a note for as long as it lasts; the rest ring out.
// A few are generated instead (see synths.js): `synth` for pitched, `kit` for drums.
const family = (id, name, paper, sustain, list) => ({
  id, name, paper,
  instruments: list.map(([program, file, label, extra]) => ({ id: extra?.synth ?? file, program, file, label, sustain, family: id, ...extra })),
});

export const FAMILIES = [
  family('piano', 'Piano', '#a3d9ee', false, [
    [0, 'acoustic_grand_piano', 'Grand piano'], [1, 'bright_acoustic_piano', 'Bright piano'],
    [3, 'honkytonk_piano', 'Honky-tonk'], [4, 'electric_piano_1', 'Electric piano'],
    [5, 'electric_piano_2', 'FM piano'], [6, 'harpsichord', 'Harpsichord'], [7, 'clavinet', 'Clavinet'],
  ]),
  family('guitar', 'Guitar', '#f6b955', false, [
    [24, 'acoustic_guitar_nylon', 'Nylon guitar'], [25, 'acoustic_guitar_steel', 'Steel guitar'],
    [26, 'electric_guitar_jazz', 'Jazz guitar'], [27, 'electric_guitar_clean', 'Clean electric'],
    [29, 'overdriven_guitar', 'Overdriven'], [30, 'distortion_guitar', 'Distorted'],
    [105, 'banjo', 'Banjo'], [104, 'sitar', 'Sitar'], [107, 'koto', 'Koto'], [106, 'shamisen', 'Shamisen'],
  ]),
  family('bass', 'Bass', '#f0946f', false, [
    [32, 'acoustic_bass', 'Upright bass'], [33, 'electric_bass_finger', 'Fingered bass'],
    [34, 'electric_bass_pick', 'Picked bass'], [35, 'fretless_bass', 'Fretless bass'],
    [36, 'slap_bass_1', 'Slap bass'], [38, 'synth_bass_1', 'Synth bass'],
    [39, 'synth_bass_2', '808 bass', { synth: 'bass808' }],
  ]),
  family('strings', 'Strings', '#f5a3ba', true, [
    [40, 'violin', 'Violin'], [41, 'viola', 'Viola'], [42, 'cello', 'Cello'],
    [43, 'contrabass', 'Double bass'], [48, 'string_ensemble_1', 'String section'],
    [44, 'tremolo_strings', 'Tremolo strings'],
  ]),
  family('plucked', 'Bells & plucks', '#93e0c8', false, [
    [10, 'music_box', 'Music box'], [11, 'vibraphone', 'Vibraphone'], [12, 'marimba', 'Marimba'],
    [13, 'xylophone', 'Xylophone'], [9, 'glockenspiel', 'Glockenspiel'], [8, 'celesta', 'Celesta'],
    [14, 'tubular_bells', 'Tubular bells'], [46, 'orchestral_harp', 'Harp'],
    [45, 'pizzicato_strings', 'Pizzicato'], [108, 'kalimba', 'Kalimba'], [114, 'steel_drums', 'Steel drums'],
    [113, 'agogo', 'Cowbell', { synth: 'cowbell' }],
  ]),
  family('brass', 'Brass', '#f7de62', true, [
    [56, 'trumpet', 'Trumpet'], [59, 'muted_trumpet', 'Muted trumpet'], [57, 'trombone', 'Trombone'],
    [60, 'french_horn', 'French horn'], [58, 'tuba', 'Tuba'], [61, 'brass_section', 'Brass section'],
  ]),
  family('winds', 'Winds', '#abdf9c', true, [
    [73, 'flute', 'Flute'], [72, 'piccolo', 'Piccolo'], [71, 'clarinet', 'Clarinet'], [68, 'oboe', 'Oboe'],
    [70, 'bassoon', 'Bassoon'], [64, 'soprano_sax', 'Soprano sax'], [65, 'alto_sax', 'Alto sax'],
    [66, 'tenor_sax', 'Tenor sax'], [75, 'pan_flute', 'Pan flute'], [79, 'ocarina', 'Ocarina'],
    [77, 'shakuhachi', 'Shakuhachi'], [109, 'bagpipe', 'Bagpipe'],
  ]),
  family('organ', 'Organ', '#eec49a', true, [
    [19, 'church_organ', 'Church organ'], [16, 'drawbar_organ', 'Drawbar organ'], [18, 'rock_organ', 'Rock organ'],
    [21, 'accordion', 'Accordion'], [22, 'harmonica', 'Harmonica'],
  ]),
  family('voice', 'Voices', '#e0c3f2', true, [
    [52, 'choir_aahs', 'Choir aahs'], [53, 'voice_oohs', 'Voice oohs'], [54, 'synth_choir', 'Synth choir'],
  ]),
  family('synth', 'Synth', '#b9adff', true, [
    [80, 'lead_1_square', 'Square lead'], [81, 'lead_2_sawtooth', 'Saw lead'], [82, 'lead_3_calliope', 'Calliope'],
    [88, 'pad_1_new_age', 'New age pad'], [89, 'pad_2_warm', 'Warm pad'], [90, 'pad_3_polysynth', 'Polysynth'],
    [50, 'synth_strings_1', 'Synth strings'], [62, 'synth_brass_1', 'Synth brass'],
  ]),
];

// Drums use General MIDI's drum channel, where the program picks a whole kit.
export const DRUM_FAMILY = {
  id: 'drums', name: 'Drum kits', paper: '#f1efff',
  instruments: [
    { id: 'kit808', kit: 'kit808', program: 25, label: '808 kit', family: 'drums' },
    { id: 'kitChip', kit: 'kitChip', program: 24, label: 'Chiptune kit', family: 'drums' },
  ],
};

// One-click line-ups for a split song: [instrument id, what to play].
export const STYLES = [
  { name: 'Phonk', drums: ['kit808', 'notes'], bass: ['bass808', 'notes'], other: ['cowbell', 'notes'], vocals: ['choir_aahs', 'real'] },
  { name: 'Piano', drums: ['kit808', 'off'], bass: ['acoustic_grand_piano', 'notes'], other: ['acoustic_grand_piano', 'notes'], vocals: ['acoustic_grand_piano', 'notes'] },
  { name: 'Rock', drums: ['kit808', 'real'], bass: ['electric_bass_pick', 'notes'], other: ['overdriven_guitar', 'notes'], vocals: ['electric_guitar_clean', 'real'] },
  { name: 'Orchestra', drums: ['kit808', 'off'], bass: ['contrabass', 'notes'], other: ['string_ensemble_1', 'notes'], vocals: ['flute', 'notes'] },
  { name: 'Music box', drums: ['kit808', 'off'], bass: ['vibraphone', 'notes'], other: ['music_box', 'notes'], vocals: ['celesta', 'notes'] },
  { name: '8-bit', drums: ['kitChip', 'notes'], bass: ['synth_bass_1', 'notes'], other: ['lead_1_square', 'notes'], vocals: ['lead_2_sawtooth', 'notes'] },
];

export const INSTRUMENTS = FAMILIES.flatMap((f) => f.instruments);
export const familyOf = (instrument) => [DRUM_FAMILY, ...FAMILIES].find((f) => f.id === instrument.family);
export const instrumentById = (id) => [...DRUM_FAMILY.instruments, ...INSTRUMENTS].find((i) => i.id === id);
