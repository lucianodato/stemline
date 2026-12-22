#pragma once

#include "Engine/RenderCache.h"

#include <vector>

namespace stemline::mixdown
{
/** A user-defined mix of selected stems from one completed result. Stems are
    summed additively at unity gain, so leaving Drums out of a four-stem result
    yields a drumless mix built from Vocals + Bass + Other. name is the friendly
    label used for the exported file and the drag-ready file.
*/
struct Recipe
{
    /** Caller-stable identifier for this mix in the render cache. */
    juce::String id;
    juce::String name;
    juce::StringArray stemIds;
};

/** Measurements of one rendered mixdown. peak is the maximum absolute sample
    across all channels before any downstream fixed-point conversion; it may
    exceed 1.0 because both the cache and exported file are 32-bit float.
*/
struct RenderInfo
{
    float peak = 0.0f;
    double sampleRate = 0.0;
    int numChannels = 0;
    juce::int64 frameCount = 0;
};

/** One rendered, cached and drag-ready mixdown produced by exportMixdownsTo. */
struct RenderedMixdown
{
    Recipe recipe;
    /** Canonical float WAV under <job>/exports/<recipe-id>/. */
    juce::File cachedFile;
    /** Friendly-named hard link (or copy) under <job>/drop/ for DAW drags. */
    juce::File dropFile;
    /** Copy written to the user's chosen export folder. */
    juce::File exportedFile;
    RenderInfo info;
};

/** Natural "-less" label for leaving one canonical stem out: drums -> Drumless,
    vocals -> Vocalless, toms -> Tomless and so on. Stems that do not form a
    natural word fall back to "No <label>".
*/
juce::String stemlessName (const juce::String& stemId, const juce::String& label = {});

/** Canonical form of a user-entered mix name. Surrounding whitespace, spaces
    and dots are decoration and are stripped from both ends, so " Drumless... "
    becomes "Drumless" and ". . Drumless . ." becomes "Drumless". Internal
    punctuation and spacing are preserved ("Instrumental (no drums)",
    "My..Mix"). A name made only of dots/spaces becomes empty.

    This is the single source of truth for the mix name: validation,
    outputFileName(), the recipe kept in RenderedMixdown and the cache, drop and
    export file names all use it. It does not decide whether the remaining name
    is usable; see mixNameError().
*/
juce::String normaliseMixName (const juce::String& rawName);

/** Returns an empty string when rawName can be used for a mix export, otherwise
    the user-facing reason (the same message validateRecipe() reports). A name
    is usable when, after normaliseMixName(), its sanitised file-name component
    still contains at least one ASCII letter or digit. Blank names, dot-only
    names ("...", ".", ".."), symbol-only names ("///", "---", "()") and names
    written only in non-Latin scripts are rejected.
*/
juce::String mixNameError (const juce::String& rawName);

/** Suggests a mix name from the included stems. All stems gives "Full Mix";
    leaving one stem out gives its -less name; selecting one stem of several
    gives "<Stem> Only"; other combinations give "No <excluded> + ...".
*/
juce::String defaultMixName (const RenderCache& cache, const juce::StringArray& includedStemIds);

/** Friendly WAV file name shared by export and drag-and-drop, e.g.
    "My Song - Drumless.wav". The mix name is normalised with
    normaliseMixName() first ("Drumless..." -> "Drumless") and then sanitised
    like a stem label. An unusable name falls back to the generic "Stem"
    component; callers that need to reject it should use mixNameError() or
    validateRecipe().
*/
juce::String outputFileName (const juce::String& clipName, const juce::String& mixName);

/** Checks a recipe against a loaded result and stores the canonical mix name
    (normaliseMixName(recipe.name)) back into recipe.name when it succeeds, so
    a queued mix displays, collides and exports under the same name. On failure
    the recipe is left untouched and error explains why. Fails closed for an
    empty or punctuation-only name, no included stems, duplicate or unknown
    stems, or incomplete cached audio.
*/
bool validateRecipe (const RenderCache& cache, Recipe& recipe, juce::String& error);

/** Const overload of validateRecipe(): validates the recipe as given without
    modifying the caller's copy. Use the non-const overload above to receive the
    canonical mix name.
*/
bool validateRecipe (const RenderCache& cache, const Recipe& recipe, juce::String& error);

/** Sums the recipe's stems at unity gain into destination, replacing its
    contents. The result has cache.numChannels channels and cache.frameCount
    frames. Shared by the file exporter and tests.
*/
bool renderToBuffer (const RenderCache& cache,
                     const Recipe& recipe,
                     juce::AudioBuffer<float>& destination,
                     float& peak,
                     juce::String& error);

/** Renders a recipe as an IEEE float32 WAV at the cache's sample rate, channel
    layout and exact frame count. Writes to a temporary sibling first and only
    replaces targetFile once the complete file was written.
*/
bool renderToWav (const RenderCache& cache,
                  const Recipe& recipe,
                  const juce::File& targetFile,
                  RenderInfo& info,
                  juce::String& error);

/** Exports a completed result in one operation.

    - includeIndividualStems copies every cached stem unchanged to
      destinationDirectory with its existing friendly name.
    - Each recipe is summed and written to destinationDirectory as
      "<clip> - <normalised mix name>.wav" (IEEE float32 at the render rate).
    - Every rendered mix is also retained under <job>/exports/<recipe id>/ and
      linked into <job>/drop/ as a friendly-named drag-ready file. The record
      in exported carries the canonical (normalised) recipe name.

    All recipes and output-file names are validated before anything is
    written or the destination folder is created, including collision checks
    on the normalised names. exported receives one record per recipe and
    stemsExported the number of individual stem files copied. On failure error
    explains why and exported is left empty.
*/
bool exportMixdownsTo (const RenderCache& cache,
                       const juce::File& destinationDirectory,
                       const juce::String& clipName,
                       const std::vector<Recipe>& recipes,
                       bool includeIndividualStems,
                       std::vector<RenderedMixdown>& exported,
                       int& stemsExported,
                       juce::String& error);
}
