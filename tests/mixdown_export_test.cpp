// Native unit tests for custom mixdown exports: automatic "-less" naming,
// additive rendering, float WAV output, export-folder copies and drag-ready
// cache files. Built only when -DSTEMLINE_BUILD_TESTS=ON; no weights or GPU
// are required.

#include "Engine/MixdownExporter.h"
#include "AppPaths.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <cmath>
#include <cstdio>
#include <memory>

#if JUCE_MAC || JUCE_LINUX
 #include <sys/stat.h>
#endif

using namespace stemline;
using namespace stemline::mixdown;

namespace
{
int failures = 0;

#define CHECK(condition)                                                                                    \
    do                                                                                                      \
    {                                                                                                       \
        if (! (condition))                                                                                  \
        {                                                                                                   \
            std::fprintf (stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                     \
            ++failures;                                                                                     \
        }                                                                                                   \
    } while (false)

bool nearlyEqual (float a, float b, float tolerance = 1.0e-6f)
{
    return std::abs (a - b) <= tolerance;
}

juce::StringArray ids (std::initializer_list<const char*> values)
{
    juce::StringArray result;
    for (const auto* value : values)
        result.add (value);
    return result;
}

/** Deterministic signed signal for one cache stem. */
float sourceSample (int canonicalIndex, int channel, int frame)
{
    const auto base = static_cast<float> (canonicalIndex + 1) * 0.031f;
    const auto shape = 0.35f + static_cast<float> ((frame * 7 + channel * 5) % 19) / 19.0f;
    const auto sign = ((frame + channel + canonicalIndex) % 2 == 0) ? 1.0f : -1.0f;
    return sign * base * shape;
}

std::shared_ptr<RenderCache> makeCache (juce::StringArray stemIds, int frames = 96, double sampleRate = 48000.0)
{
    auto cache = std::make_shared<RenderCache>();
    cache->modelId = "htdemucs-4";
    cache->modelName = "HTDemucs 4";
    cache->architecture = "htdemucs";
    cache->device = "mlx-metal";
    cache->sampleRate = sampleRate;
    cache->frameCount = frames;
    cache->numChannels = 2;
    cache->sourceSampleRate = sampleRate;
    cache->sourceFrameCount = frames;
    for (const auto& id : stemIds)
    {
        StemBuffer stem;
        stem.id = id;
        stem.label = displayStemName (id);
        stem.mixIndex = canonicalStemIndex (id);
        stem.audio.setSize (cache->numChannels, frames);
        for (int channel = 0; channel < cache->numChannels; ++channel)
            for (int frame = 0; frame < frames; ++frame)
                stem.audio.setSample (channel, frame, sourceSample (stem.mixIndex, channel, frame));
        stem.peak = stem.audio.getMagnitude (0, frames);
        cache->stems.push_back (std::move (stem));
    }
    return cache;
}

Recipe recipeFor (const juce::String& id, const juce::String& name, const juce::StringArray& stemIds)
{
    Recipe recipe;
    recipe.id = id;
    recipe.name = name;
    recipe.stemIds = stemIds;
    return recipe;
}

bool writeFloatWav (const juce::File& file, const juce::AudioBuffer<float>& audio, double sampleRate)
{
    if (! file.getParentDirectory().isDirectory())
        file.getParentDirectory().createDirectory();
    file.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream (file.createOutputStream().release());
    if (stream == nullptr)
        return false;
    auto options = juce::AudioFormatWriterOptions {}
                       .withSampleRate (sampleRate)
                       .withNumChannels (audio.getNumChannels())
                       .withBitsPerSample (32)
                       .withSampleFormat (juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
    auto writer = wav.createWriterFor (stream, options);
    if (writer == nullptr)
        return false;
    const bool ok = writer->writeFromAudioSampleBuffer (audio, 0, audio.getNumSamples());
    writer.reset();
    return ok;
}

std::unique_ptr<juce::AudioFormatReader> openWav (const juce::File& file)
{
    juce::WavAudioFormat wav;
    return std::unique_ptr<juce::AudioFormatReader> (wav.createReaderFor (file.createInputStream().release(), true));
}

juce::MemoryBlock readBytes (const juce::File& file)
{
    juce::MemoryBlock bytes;
    if (! file.loadFileAsData (bytes))
        return {};
    return bytes;
}

void checkAgainstStems (const juce::AudioBuffer<float>& mixed,
                        const RenderCache& cache,
                        const juce::StringArray& included,
                        int frames)
{
    CHECK (mixed.getNumChannels() == cache.numChannels);
    CHECK (mixed.getNumSamples() == frames);
    for (int channel = 0; channel < cache.numChannels; ++channel)
    {
        for (int frame = 0; frame < frames; ++frame)
        {
            float expected = 0.0f;
            for (const auto& id : included)
                expected += sourceSample (canonicalStemIndex (id), channel, frame);
            if (! nearlyEqual (mixed.getSample (channel, frame), expected, 1.0e-5f))
            {
                std::fprintf (stderr, "FAIL mixed sample mismatch ch=%d frame=%d got=%f expected=%f\n",
                              channel, frame, mixed.getSample (channel, frame), expected);
                ++failures;
                return;
            }
        }
    }
}

void testAutomaticNames()
{
    CHECK (stemlessName ("drums", "Drums") == "Drumless");
    CHECK (stemlessName ("vocals", "Vocals") == "Vocalless");
    CHECK (stemlessName ("bass", "Bass") == "Bassless");
    CHECK (stemlessName ("other", "Other") == "Otherless");
    CHECK (stemlessName ("guitar") == "Guitarless");
    CHECK (stemlessName ("piano") == "Pianoless");
    CHECK (stemlessName ("kick") == "Kickless");
    CHECK (stemlessName ("snare") == "Snareless");
    CHECK (stemlessName ("toms", "Toms") == "Tomless");
    CHECK (stemlessName ("hh", "Hi-Hat") == "Hi-Hatless");
    CHECK (stemlessName ("ride") == "Rideless");
    CHECK (stemlessName ("crash") == "Crashless");
    CHECK (stemlessName ("noise") == "Noiseless");
    CHECK (stemlessName ("noreverb", "Dry") == "No Dry");
    CHECK (stemlessName ("custom", "Lead Synth") == "No Lead Synth");

    CHECK (outputFileName ("My Song.wav", "Drumless") == "My Song - Drumless.wav");
    CHECK (outputFileName ("/tmp/My:Song.wav", "Drum/Bass less!") == "MySong - DrumBass less.wav");
    CHECK (outputFileName ("", "Drumless") == "Clip - Drumless.wav");

    const auto fourStem = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 8);
    CHECK (defaultMixName (*fourStem, ids ({ "vocals", "drums", "bass", "other" })) == "Full Mix");
    CHECK (defaultMixName (*fourStem, ids ({ "vocals", "bass", "other" })) == "Drumless");
    CHECK (defaultMixName (*fourStem, ids ({ "vocals", "drums", "other" })) == "Bassless");
    CHECK (defaultMixName (*fourStem, ids ({ "drums", "bass", "other" })) == "Vocalless");
    CHECK (defaultMixName (*fourStem, ids ({ "vocals", "drums", "bass" })) == "Otherless");
    CHECK (defaultMixName (*fourStem, ids ({ "bass" })) == "Bass Only");
    CHECK (defaultMixName (*fourStem, ids ({ "vocals", "other" })) == "No Drums + Bass");
    CHECK (defaultMixName (*fourStem, ids ({ "drums", "bass" })) == "No Vocals + Other");
    CHECK (defaultMixName (*fourStem, juce::StringArray()) == "Empty Mix");
    CHECK (defaultMixName (*fourStem, ids ({ "VOCALS", "Bass", "OTHER" })) == "Drumless");

    const auto twoStem = makeCache (ids ({ "vocals", "other" }), 8);
    CHECK (defaultMixName (*twoStem, ids ({ "other" })) == "Other Only");
    CHECK (defaultMixName (*twoStem, ids ({ "vocals" })) == "Vocals Only");

    const auto drums = makeCache (ids ({ "kick", "snare", "toms", "hh", "ride", "crash" }), 8);
    CHECK (defaultMixName (*drums, ids ({ "kick", "toms", "hh", "ride", "crash" })) == "Snareless");
    CHECK (defaultMixName (*drums, ids ({ "kick", "snare", "hh", "ride", "crash" })) == "Tomless");
    CHECK (defaultMixName (*drums, ids ({ "kick", "snare", "toms", "ride", "crash" })) == "Hi-Hatless");
}

void testMixNameNormalisation()
{
    // Non-ASCII test values are written as explicit UTF-8 bytes so the suite
    // does not depend on the compiler's source character set.
    const juce::String cafeMix = juce::String::fromUTF8 ("Caf\xC3\xA9 Mix");
    const juce::String cafe = juce::String::fromUTF8 ("Caf\xC3\xA9");
    const juce::String japaneseMix = juce::String::fromUTF8 ("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E Mix");
    const juce::String japanese = juce::String::fromUTF8 ("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E");
    const juce::String accentedE = juce::String::fromUTF8 ("\xC3\x89");
    const juce::String emoji = juce::String::fromUTF8 ("\xF0\x9F\x98\x80");
    const juce::String ellipsis = juce::String::fromUTF8 ("\xE2\x80\xA6");

    constexpr const char* needsLetter = "The mix name needs at least one letter or digit to form a file name.";
    struct MixNameCase
    {
        juce::String raw;
        juce::String normalised;
        const char* error; // Empty when the name is usable; otherwise the exact error.
    };
    const MixNameCase cases[]
    {
        // Ordinary ASCII names are preserved, including internal punctuation.
        { "Drumless", "Drumless", "" },
        { "Instrumental (no drums)", "Instrumental (no drums)", "" },
        { "My Mix v2.1", "My Mix v2.1", "" },
        { "My..Mix", "My..Mix", "" },
        { "Take_2 - final", "Take_2 - final", "" },
        { "7", "7", "" },
        // Surrounding whitespace, spaces and dots are decoration.
        { "  Drumless  ", "Drumless", "" },
        { "\tDrumless\n", "Drumless", "" },
        { "Drumless...", "Drumless", "" },
        { "Drumless . . .", "Drumless", "" },
        { "...Drumless...", "Drumless", "" },
        { " . Drumless . ", "Drumless", "" },
        { " . . Drumless . . ", "Drumless", "" },
        { ". .\tDrumless\t. .", "Drumless", "" },
        // Non-ASCII letters stay in the display name as long as an ASCII
        // letter or digit survives in the sanitised file-name component.
        { cafeMix + "...", cafeMix, "" },
        { cafe, cafe, "" },
        { juce::String (" ") + japaneseMix + " ", japaneseMix, "" },
        // Blank and dot-only names leave nothing usable.
        { "", "", "Give the mix a name." },
        { "   ", "", "Give the mix a name." },
        { "\t\n", "", "Give the mix a name." },
        { ".", "", needsLetter },
        { "..", "", needsLetter },
        { "...", "", needsLetter },
        { " . . . ", "", needsLetter },
        { "  ...  ", "", needsLetter },
        // Punctuation-only names have no ASCII letter or digit in the
        // sanitised component, so they cannot form a file name.
        { "///", "///", needsLetter },
        { "---", "---", needsLetter },
        { "___", "___", needsLetter },
        { "()", "()", needsLetter },
        { "(...)", "(...)", needsLetter },
        { " - ", "-", needsLetter },
        { "!!!", "!!!", needsLetter },
        // Names written only with non-ASCII characters (non-Latin scripts,
        // accents or symbols) sanitise to nothing usable; the ASCII
        // requirement is intentional and documented.
        { japanese, japanese, needsLetter },
        { accentedE, accentedE, needsLetter },
        { emoji, emoji, needsLetter },
        { ellipsis, ellipsis, needsLetter },
    };

    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 8);
    for (const auto& testCase : cases)
    {
        const juce::String expectedError (testCase.error);
        const auto actualName = normaliseMixName (testCase.raw);
        if (actualName != testCase.normalised)
        {
            std::fprintf (stderr, "FAIL normaliseMixName(\"%s\") = \"%s\", expected \"%s\"\n",
                          testCase.raw.toRawUTF8(), actualName.toRawUTF8(), testCase.normalised.toRawUTF8());
            ++failures;
        }

        const auto actualError = mixNameError (testCase.raw);
        if (actualError != expectedError)
        {
            std::fprintf (stderr, "FAIL mixNameError(\"%s\") = \"%s\", expected \"%s\"\n",
                          testCase.raw.toRawUTF8(), actualError.toRawUTF8(), testCase.error);
            ++failures;
        }

        // The mutating overload is the one addMix() calls: it reports the same
        // verdict and stores the canonical name only on success, leaving a
        // rejected recipe exactly as typed.
        auto recipe = recipeFor ("case", testCase.raw, ids ({ "vocals" }));
        juce::String error;
        const bool valid = validateRecipe (*cache, recipe, error);
        if (valid != expectedError.isEmpty())
        {
            std::fprintf (stderr, "FAIL validateRecipe(\"%s\") valid=%d, expected %d (error \"%s\")\n",
                          testCase.raw.toRawUTF8(), valid ? 1 : 0, expectedError.isEmpty() ? 1 : 0, error.toRawUTF8());
            ++failures;
        }
        else if (valid)
        {
            if (recipe.name != testCase.normalised || error.isNotEmpty())
            {
                std::fprintf (stderr, "FAIL validateRecipe(\"%s\") stored \"%s\" (error \"%s\")\n",
                              testCase.raw.toRawUTF8(), recipe.name.toRawUTF8(), error.toRawUTF8());
                ++failures;
            }
        }
        else if (recipe.name != testCase.raw || error != expectedError)
        {
            std::fprintf (stderr, "FAIL rejected validateRecipe(\"%s\") mutated name to \"%s\" or error \"%s\"\n",
                          testCase.raw.toRawUTF8(), recipe.name.toRawUTF8(), error.toRawUTF8());
            ++failures;
        }

        // The const overload validates without mutating and agrees.
        const auto constRecipe = recipeFor ("case", testCase.raw, ids ({ "vocals" }));
        juce::String constError;
        if (validateRecipe (*cache, constRecipe, constError) != expectedError.isEmpty()
            || constRecipe.name != testCase.raw || constError != expectedError)
        {
            std::fprintf (stderr, "FAIL const validateRecipe(\"%s\") disagreed or mutated the recipe\n",
                          testCase.raw.toRawUTF8());
            ++failures;
        }
    }

    // outputFileName() normalises the mix name exactly like validation does,
    // so the preview, collision checks and exported names agree.
    CHECK (outputFileName ("My Song.wav", "Drumless") == "My Song - Drumless.wav");
    CHECK (outputFileName ("My Song.wav", "  Drumless...  ") == "My Song - Drumless.wav");
    CHECK (outputFileName ("My Song.wav", "...Drumless...") == "My Song - Drumless.wav");
    CHECK (outputFileName ("My Song.wav", " . . Drumless . . ") == "My Song - Drumless.wav");
    CHECK (outputFileName ("My Song.wav", "Instrumental (no drums)...") == "My Song - Instrumental (no drums).wav");
    CHECK (outputFileName ("My Song.wav", "My..Mix") == "My Song - My..Mix.wav");
    CHECK (outputFileName ("My Song.wav", cafeMix + "...") == "My Song - Caf Mix.wav");
    CHECK (outputFileName ("My Song.wav", japaneseMix) == "My Song - Mix.wav");
    // Unusable names fall back to the generic "Stem" component in the preview
    // helper; mixNameError()/validateRecipe() reject them before any export.
    CHECK (outputFileName ("My Song.wav", "...") == "My Song - Stem.wav");
    CHECK (outputFileName ("My Song.wav", "///") == "My Song - Stem.wav");
}

void testRecipeValidation()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 32);
    juce::String error;
    CHECK (validateRecipe (*cache, recipeFor ("id", "Drumless", ids ({ "VOCALS", "Bass ", "OTHER" })), error));
    CHECK (error.isEmpty());

    error.clear();
    CHECK (! validateRecipe (*cache, recipeFor ("id", "  ", ids ({ "vocals" })), error));
    CHECK (error.contains ("name"));

    error.clear();
    CHECK (! validateRecipe (*cache, recipeFor ("id", "///", ids ({ "vocals" })), error));
    CHECK (error.contains ("file name"));

    error.clear();
    CHECK (! validateRecipe (*cache, recipeFor ("id", "Nothing", {}), error));
    CHECK (error.contains ("at least one stem"));

    error.clear();
    CHECK (! validateRecipe (*cache, recipeFor ("id", "Unknown", ids ({ "vocals", "guitar" })), error));
    CHECK (error.contains ("Guitar"));
    CHECK (error.contains ("not part"));

    error.clear();
    CHECK (! validateRecipe (*cache, recipeFor ("id", "Twice", ids ({ "vocals", "drums", "Vocals" })), error));
    CHECK (error.contains ("more than once"));

    auto incomplete = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 32);
    incomplete->stems[2].audio.setSize (2, 16);
    error.clear();
    CHECK (validateRecipe (*incomplete, recipeFor ("id", "Bassless", ids ({ "vocals", "drums", "other" })), error));
    CHECK (error.isEmpty()); // Other stems are still complete and valid.
    error.clear();
    CHECK (validateRecipe (*incomplete, recipeFor ("id", "Drumless", ids ({ "vocals", "bass", "other" })), error) == false);
    CHECK (error.contains ("incomplete"));

    auto empty = std::make_shared<RenderCache>();
    error.clear();
    CHECK (! validateRecipe (*empty, recipeFor ("id", "Drumless", ids ({ "vocals" })), error));
    CHECK (error.contains ("no usable audio"));
}

void testAdditiveMixInMemory()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 96);
    const auto drumless = recipeFor ("mix-1", "Drumless", ids ({ "vocals", "bass", "other" }));

    juce::AudioBuffer<float> mixed;
    float peak = 0.0f;
    juce::String error;
    CHECK (renderToBuffer (*cache, drumless, mixed, peak, error));
    CHECK (error.isEmpty());
    checkAgainstStems (mixed, *cache, ids ({ "vocals", "bass", "other" }), 96);
    for (int channel = 0; channel < 2; ++channel)
        CHECK (peak >= mixed.getMagnitude (channel, 0, 96));
    CHECK (nearlyEqual (peak, juce::jmax (mixed.getMagnitude (0, 0, 96), mixed.getMagnitude (1, 0, 96))));

    // Excluding the drums must differ from the full sum, and the full mix
    // equals the additive sum of all four stems.
    juce::AudioBuffer<float> full;
    float fullPeak = 0.0f;
    CHECK (renderToBuffer (*cache, recipeFor ("mix-2", "Full Mix", ids ({ "vocals", "drums", "bass", "other" })), full, fullPeak, error));
    checkAgainstStems (full, *cache, ids ({ "vocals", "drums", "bass", "other" }), 96);
    bool differs = false;
    for (int channel = 0; channel < 2; ++channel)
        for (int frame = 0; frame < 96; ++frame)
            if (! nearlyEqual (full.getSample (channel, frame), mixed.getSample (channel, frame)))
                differs = true;
    CHECK (differs);

    // A single selected stem is passed through unchanged.
    juce::AudioBuffer<float> vocalsOnly;
    float vocalsPeak = 0.0f;
    CHECK (renderToBuffer (*cache, recipeFor ("mix-3", "Vocals Only", ids ({ "vocals" })), vocalsOnly, vocalsPeak, error));
    checkAgainstStems (vocalsOnly, *cache, ids ({ "vocals" }), 96);
    CHECK (vocalsPeak > 0.0f);

    // Float output is not clipped or limited at 1.0.
    auto hot = std::make_shared<RenderCache>();
    hot->sampleRate = 48000.0;
    hot->frameCount = 8;
    hot->numChannels = 2;
    for (const auto* id : { "vocals", "bass", "other" })
    {
        StemBuffer stem;
        stem.id = id;
        stem.label = displayStemName (id);
        stem.mixIndex = canonicalStemIndex (id);
        stem.audio.setSize (2, 8);
        for (int channel = 0; channel < 2; ++channel)
            for (int frame = 0; frame < 8; ++frame)
                stem.audio.setSample (channel, frame, channel == 0 ? 0.75f : -0.5f);
        hot->stems.push_back (std::move (stem));
    }
    juce::AudioBuffer<float> hotMixed;
    float hotPeak = 0.0f;
    CHECK (renderToBuffer (*hot, recipeFor ("hot", "Drumless", ids ({ "vocals", "bass", "other" })), hotMixed, hotPeak, error));
    CHECK (nearlyEqual (hotPeak, 2.25f));
    CHECK (nearlyEqual (hotMixed.getSample (0, 0), 2.25f));
    CHECK (nearlyEqual (hotMixed.getSample (1, 7), -1.5f));

    juce::AudioBuffer<float> untouched;
    error.clear();
    CHECK (! renderToBuffer (*cache, recipeFor ("bad", "Bad", ids ({ "vocals", "triangle" })), untouched, hotPeak, error));
    CHECK (error.contains ("Triangle") || error.contains ("triangle"));
}

void testFloatWavOutput()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 240000);
    const auto recipe = recipeFor ("mix-wav", "Drumless", ids ({ "vocals", "bass", "other" }));
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-mix-wav-test-" + juce::Uuid().toString());
    const auto target = root.getChildFile ("nested").getChildFile ("My Song - Drumless.wav");
    RenderInfo info;
    juce::String error;
    CHECK (renderToWav (*cache, recipe, target, info, error));
    CHECK (error.isEmpty());
    CHECK (target.existsAsFile());
    CHECK (info.frameCount == 240000);
    CHECK (info.numChannels == 2);
    CHECK (info.sampleRate == 48000.0);
    CHECK (info.peak > 0.0f);

    juce::AudioBuffer<float> reference;
    float referencePeak = 0.0f;
    CHECK (renderToBuffer (*cache, recipe, reference, referencePeak, error));
    CHECK (nearlyEqual (referencePeak, info.peak));

    const auto reader = openWav (target);
    CHECK (reader != nullptr);
    if (reader != nullptr)
    {
        CHECK (reader->sampleRate == 48000.0);
        CHECK (reader->numChannels == 2);
        CHECK (reader->bitsPerSample == 32);
        CHECK (reader->usesFloatingPointData);
        CHECK (reader->lengthInSamples == 240000);
        juce::AudioBuffer<float> decoded (2, 240000);
        CHECK (reader->read (&decoded, 0, 240000, 0, true, true));
        // The streaming WAV renderer and the in-memory renderer sum in the
        // same order and agree on every sample, including chunk boundaries.
        bool bitIdentical = true;
        for (int channel = 0; channel < 2 && bitIdentical; ++channel)
            for (int frame = 0; frame < 240000; ++frame)
                if (decoded.getSample (channel, frame) != reference.getSample (channel, frame))
                {
                    bitIdentical = false;
                    break;
                }
        CHECK (bitIdentical);
        for (int channel = 0; channel < 2; ++channel)
        {
            for (const int frame : { 0, 1, 17, 16383, 16384, 131071, 239999 })
            {
                const float expected = sourceSample (canonicalStemIndex ("vocals"), channel, frame)
                                     + sourceSample (canonicalStemIndex ("bass"), channel, frame)
                                     + sourceSample (canonicalStemIndex ("other"), channel, frame);
                CHECK (nearlyEqual (decoded.getSample (channel, frame), expected));
            }
        }
    }
    // The temporary sibling used for atomic replacement is gone.
    CHECK (root.getChildFile ("nested").getNumberOfChildFiles (juce::File::findFiles, "*") == 1);

    // A second render at another rate overwrites the stale target cleanly.
    auto slow = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 32, 44100.0);
    CHECK (renderToWav (*slow, recipeFor ("mix-wav", "Drumless", ids ({ "vocals", "bass", "other" })), target, info, error));
    CHECK (info.sampleRate == 44100.0);
    CHECK (info.frameCount == 32);
    const auto reread = openWav (target);
    CHECK (reread != nullptr);
    if (reread != nullptr)
    {
        CHECK (reread->sampleRate == 44100.0);
        CHECK (reread->lengthInSamples == 32);
    }

    error.clear();
    CHECK (! renderToWav (*cache, recipeFor ("bad", "No Stem", {}), root.getChildFile ("should-not-exist.wav"), info, error));
    CHECK (! root.getChildFile ("should-not-exist.wav").exists());
    root.deleteRecursively();
}

bool sameInode (const juce::File& a, const juce::File& b)
{
#if JUCE_MAC || JUCE_LINUX
    struct stat statA
    {
    };
    struct stat statB
    {
    };
    if (::stat (a.getFullPathName().toRawUTF8(), &statA) != 0
        || ::stat (b.getFullPathName().toRawUTF8(), &statB) != 0)
        return false;
    return statA.st_dev == statB.st_dev && statA.st_ino == statB.st_ino;
#else
    juce::ignoreUnused (a, b);
    return false;
#endif
}

void testExportWritesStemsMixesAndDropFiles()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 48, 48000.0);
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-mix-export-test-" + juce::Uuid().toString());
    const auto jobDir = root.getChildFile ("job");
    cache->jobDir = jobDir.getFullPathName();
    CHECK (jobDir.getChildFile ("stems").createDirectory());
    for (const auto& stem : cache->stems)
        CHECK (writeFloatWav (jobDir.getChildFile ("stems").getChildFile (stem.id + ".wav"), stem.audio, cache->sampleRate));

    const auto destination = root.getChildFile ("My Exports");
    const std::vector<Recipe> recipes
    {
        recipeFor ("0dce8f0c-drumless", " Drumless ", ids ({ "vocals", "bass", "other" })),
        recipeFor ("0dce8f0c-bassless", "Bassless", ids ({ "vocals", "drums", "other" }))
    };
    std::vector<RenderedMixdown> exported;
    int stemsExported = 0;
    juce::String error;
    CHECK (exportMixdownsTo (*cache, destination, "My Song.wav", recipes, true, exported, stemsExported, error));
    CHECK (error.isEmpty());
    CHECK (stemsExported == 4);
    CHECK (exported.size() == 2);

    // Standard stems keep their old names and exact contents.
    for (const auto& stem : cache->stems)
    {
        const auto copy = destination.getChildFile ("My Song - " + stem.label + ".wav");
        CHECK (copy.existsAsFile());
        const auto original = jobDir.getChildFile ("stems").getChildFile (stem.id + ".wav");
        CHECK (readBytes (copy).getSize() == readBytes (original).getSize());
        CHECK (readBytes (copy) == readBytes (original));
    }

    for (const auto& record : exported)
    {
        const auto stemName = record.recipe.name; // Trimmed by the exporter.
        CHECK (stemName == "Drumless" || stemName == "Bassless");
        const auto expectedName = "My Song - " + stemName + ".wav";
        CHECK (record.cachedFile == jobDir.getChildFile ("exports").getChildFile (record.recipe.id).getChildFile (expectedName));
        CHECK (record.dropFile == jobDir.getChildFile ("drop").getChildFile (expectedName));
        CHECK (record.exportedFile == destination.getChildFile (expectedName));
        CHECK (record.cachedFile.existsAsFile());
        CHECK (record.dropFile.existsAsFile());
        CHECK (record.exportedFile.existsAsFile());
        CHECK (record.info.frameCount == 48);
        CHECK (record.info.numChannels == 2);
        CHECK (record.info.sampleRate == 48000.0);
        CHECK (record.info.peak > 0.0f);
        // Dragging exposes the cached WAV itself: no copy or re-encode.
        CHECK (sameInode (record.cachedFile, record.dropFile));
        CHECK (readBytes (record.exportedFile) == readBytes (record.cachedFile));

        const auto reader = openWav (record.exportedFile);
        CHECK (reader != nullptr);
        if (reader != nullptr)
        {
            CHECK (reader->usesFloatingPointData);
            CHECK (reader->bitsPerSample == 32);
            CHECK (reader->lengthInSamples == 48);
            juce::AudioBuffer<float> decoded (2, 48);
            CHECK (reader->read (&decoded, 0, 48, 0, true, true));
            checkAgainstStems (decoded, *cache, record.recipe.stemIds, 48);
        }
        // No half-written temporary files remain beside the render.
        CHECK (record.cachedFile.getParentDirectory().getNumberOfChildFiles (juce::File::findFiles, "*") == 1);
    }
    CHECK (exported[0].recipe.stemIds == ids ({ "vocals", "bass", "other" }));
    CHECK (exported[1].recipe.stemIds == ids ({ "vocals", "drums", "other" }));
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 6);
    juce::Array<juce::File> leftoverParts;
    jobDir.getChildFile ("exports").findChildFiles (leftoverParts, juce::File::findFiles, true, "*.part");
    CHECK (leftoverParts.isEmpty());

    // Exporting only a mix skips individual stems and overwrites any stale
    // file at the destination with the newly rendered float WAV.
    CHECK (exported[0].exportedFile.replaceWithText ("stale bytes"));
    std::vector<RenderedMixdown> mixOnly;
    CHECK (exportMixdownsTo (*cache, destination, "My Song.wav",
                             { recipeFor ("0dce8f0c-drumless", "Drumless", ids ({ "vocals", "bass", "other" })) },
                             false, mixOnly, stemsExported, error));
    CHECK (error.isEmpty());
    CHECK (stemsExported == 0);
    CHECK (mixOnly.size() == 1);
    CHECK (mixOnly[0].exportedFile.getSize() > 9);
    CHECK (readBytes (mixOnly[0].exportedFile) == readBytes (mixOnly[0].cachedFile));

    // Existing stems are refreshed too when they are included again.
    cache->stems[1].audio.applyGain (0.5f);
    CHECK (writeFloatWav (jobDir.getChildFile ("stems/drums.wav"), cache->stems[1].audio, cache->sampleRate));
    std::vector<RenderedMixdown> refreshed;
    CHECK (exportMixdownsTo (*cache, destination, "My Song.wav", {}, true, refreshed, stemsExported, error));
    CHECK (stemsExported == 4);
    CHECK (refreshed.empty());
    CHECK (readBytes (destination.getChildFile ("My Song - Drums.wav"))
          == readBytes (jobDir.getChildFile ("stems/drums.wav")));

    root.deleteRecursively();
}

void testExportNormalisesMixNames()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 32);
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-mix-name-test-" + juce::Uuid().toString());
    const auto jobDir = root.getChildFile ("job");
    cache->jobDir = jobDir.getFullPathName();
    CHECK (jobDir.getChildFile ("stems").createDirectory());
    for (const auto& stem : cache->stems)
        CHECK (writeFloatWav (jobDir.getChildFile ("stems").getChildFile (stem.id + ".wav"), stem.audio, cache->sampleRate));

    const auto destination = root.getChildFile ("out");
    std::vector<RenderedMixdown> exported;
    int stemsExported = -1;
    juce::String error;

    // Dot-only and punctuation-only names are rejected before any cache, drop
    // or export file is written, and before the chosen folder is created.
    for (const auto* badName : { "...", ".", "..", " . . . ", "///", "---", "()" })
    {
        error.clear();
        const bool rejected = ! exportMixdownsTo (*cache, destination, "My Song.wav",
                                                   { recipeFor ("mix-bad", badName, ids ({ "vocals" })) },
                                                   true, exported, stemsExported, error);
        if (! rejected || ! error.contains ("letter or digit") || ! error.contains ("file name")
            || ! exported.empty() || stemsExported != 0
            || destination.exists() || jobDir.getChildFile ("exports").exists() || jobDir.getChildFile ("drop").exists())
        {
            std::fprintf (stderr, "FAIL dot/punctuation-only export name \"%s\" was not rejected cleanly (error \"%s\")\n",
                          badName, error.toRawUTF8());
            ++failures;
        }
    }

    // Trailing dots/spaces and surrounding whitespace are stripped from the
    // queued name; the canonical name drives the recipe, cached file, drop
    // link and exported copy alike.
    const auto cafeMix = juce::String::fromUTF8 ("Caf\xC3\xA9 Mix");
    const std::vector<Recipe> recipes
    {
        recipeFor ("mix-drumless", "  Drumless...  ", ids ({ "vocals", "bass", "other" })),
        recipeFor ("mix-bassless", ". . Bassless . .", ids ({ "vocals", "drums", "other" })),
        recipeFor ("mix-cafe", cafeMix + "...", ids ({ "vocals", "drums", "bass", "other" }))
    };
    CHECK (exportMixdownsTo (*cache, destination, "My Song.wav", recipes, false, exported, stemsExported, error));
    CHECK (error.isEmpty());
    CHECK (stemsExported == 0);
    CHECK (exported.size() == 3);
    if (exported.size() == 3)
    {
        const juce::String expectedRecipes[] { "Drumless", "Bassless", cafeMix };
        const juce::String expectedFiles[] { "My Song - Drumless.wav", "My Song - Bassless.wav", "My Song - Caf Mix.wav" };
        for (size_t index = 0; index < exported.size(); ++index)
        {
            const auto& record = exported[index];
            const auto cached = jobDir.getChildFile ("exports").getChildFile (record.recipe.id).getChildFile (expectedFiles[index]);
            const auto drop = jobDir.getChildFile ("drop").getChildFile (expectedFiles[index]);
            const auto out = destination.getChildFile (expectedFiles[index]);
            if (record.recipe.name != expectedRecipes[index]
                || record.cachedFile != cached || record.dropFile != drop || record.exportedFile != out
                || ! cached.existsAsFile() || ! drop.existsAsFile() || ! out.existsAsFile()
                || ! sameInode (record.cachedFile, record.dropFile)
                || readBytes (out) != readBytes (cached))
            {
                std::fprintf (stderr, "FAIL normalised export %zu: recipe \"%s\", cached \"%s\", drop \"%s\", exported \"%s\"\n",
                              index, record.recipe.name.toRawUTF8(),
                              record.cachedFile.getFullPathName().toRawUTF8(),
                              record.dropFile.getFullPathName().toRawUTF8(),
                              record.exportedFile.getFullPathName().toRawUTF8());
                ++failures;
            }
        }
    }
    // Only canonical file names exist; nothing was written under the literal
    // trailing-dot name in any of the three locations.
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 3);
    CHECK (jobDir.getChildFile ("drop").getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 3);
    CHECK (jobDir.getChildFile ("exports").getChildFile ("mix-drumless").getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 1);
    CHECK (! destination.getChildFile ("My Song - Drumless....wav").exists());
    CHECK (! jobDir.getChildFile ("drop").getChildFile ("My Song - Drumless....wav").exists());
    CHECK (! jobDir.getChildFile ("exports").getChildFile ("mix-drumless").getChildFile ("My Song - Drumless....wav").exists());
    CHECK (! jobDir.getChildFile ("exports").getChildFile ("mix-bassless").getChildFile ("My Song - . . Bassless . ..wav").exists());

    // A trailing-dot name that normalises onto a stem file name collides just
    // like the unadorned name, before anything is written.
    const auto stemCollisionDestination = root.getChildFile ("out-stem-collision");
    CHECK (! exportMixdownsTo (*cache, stemCollisionDestination, "My Song.wav",
                               { recipeFor ("mix-vocals", "Vocals...", ids ({ "bass" })) },
                               true, exported, stemsExported, error));
    CHECK (error.contains ("both be named"));
    CHECK (error.contains ("My Song - Vocals.wav"));
    CHECK (exported.empty());
    CHECK (stemsExported == 0);
    CHECK (! stemCollisionDestination.exists());
    CHECK (jobDir.getChildFile ("drop").getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 3);

    // Two mixes that differ only in stripped decoration collide as well.
    const auto mixCollisionDestination = root.getChildFile ("out-mix-collision");
    CHECK (! exportMixdownsTo (*cache, mixCollisionDestination, "My Song.wav",
                               { recipeFor ("mix-a", "Drumless...", ids ({ "vocals" })),
                                 recipeFor ("mix-b", "..Drumless..", ids ({ "bass" })) },
                               false, exported, stemsExported, error));
    CHECK (error.contains ("both be named"));
    CHECK (error.contains ("My Song - Drumless.wav"));
    CHECK (exported.empty());
    CHECK (! mixCollisionDestination.exists());
    CHECK (jobDir.getChildFile ("drop").getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 3);

    root.deleteRecursively();
}

void testExportRejectsBadPlansBeforeWriting()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 32);
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-mix-invalid-test-" + juce::Uuid().toString());
    const auto jobDir = root.getChildFile ("job");
    cache->jobDir = jobDir.getFullPathName();
    CHECK (jobDir.getChildFile ("stems").createDirectory());
    for (const auto& stem : cache->stems)
        CHECK (writeFloatWav (jobDir.getChildFile ("stems").getChildFile (stem.id + ".wav"), stem.audio, cache->sampleRate));
    const auto destination = root.getChildFile ("out");
    std::vector<RenderedMixdown> exported;
    int stemsExported = -1;
    juce::String error;

    // Nothing chosen at all.
    CHECK (! exportMixdownsTo (*cache, destination, "Clip", {}, false, exported, stemsExported, error));
    CHECK (error.contains ("at least one"));
    CHECK (exported.empty());
    CHECK (stemsExported == 0);

    // A mix named like an exported stem would silently replace it.
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("mix-a", "Vocals", ids ({ "bass" })) },
                               true, exported, stemsExported, error));
    CHECK (error.contains ("both be named"));
    CHECK (error.contains ("Clip - Vocals.wav"));
    CHECK (exported.empty());
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);

    // Two labels that sanitise to the same file name are rejected.
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("mix-a", "Drum/less", ids ({ "vocals" })),
                                 recipeFor ("mix-b", "Drumless", ids ({ "bass" })) },
                               false, exported, stemsExported, error));
    CHECK (error.contains ("both be named"));
    CHECK (error.contains ("Clip - Drumless.wav"));
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);

    // Duplicate internal IDs and malformed IDs fail closed.
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("mix-a", "One", ids ({ "vocals" })),
                                 recipeFor ("mix-a", "Two", ids ({ "bass" })) },
                               false, exported, stemsExported, error));
    CHECK (error.contains ("more than once"));
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("../escape", "One", ids ({ "vocals" })) },
                               false, exported, stemsExported, error));
    CHECK (error.contains ("identifier"));
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);

    // Unknown stems fail during validation, before any individual stem copy.
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("mix-a", "Drumless", ids ({ "vocals", "triangle" })) },
                               true, exported, stemsExported, error));
    CHECK (error.contains ("not part"));
    CHECK (exported.empty());
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);

    // A missing cached stem fails closed even for a valid mix plan.
    CHECK (jobDir.getChildFile ("stems/drums.wav").deleteFile());
    CHECK (! exportMixdownsTo (*cache, destination, "Clip",
                               { recipeFor ("mix-a", "Drumless", ids ({ "vocals", "bass", "other" })) },
                               true, exported, stemsExported, error));
    CHECK (error.contains ("missing"));
    CHECK (exported.empty());
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 0);

    // A cache with no job folder cannot prepare drag-ready output.
    auto homeless = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 16);
    CHECK (! exportMixdownsTo (*homeless, destination, "Clip",
                               { recipeFor ("mix-a", "Drumless", ids ({ "vocals", "bass", "other" })) },
                               false, exported, stemsExported, error));
    CHECK (error.contains ("job folder"));
    root.deleteRecursively();
}

/** SR-08: individual stems can live under versioned names after an ensemble
    re-blend. Export must copy each stem's recorded sourceFile rather than
    assuming stems/<id>.wav; synthetic caches without sourceFile keep the
    historical fallback. A populated sourceFile that is missing fails closed.
*/
void testExportUsesRecordedStemSourceFile()
{
    auto cache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 48, 48000.0);
    const auto root = juce::File::getSpecialLocation (juce::File::tempDirectory)
                          .getChildFile ("stemline-mix-source-test-" + juce::Uuid().toString());
    const auto jobDir = root.getChildFile ("job");
    cache->jobDir = jobDir.getFullPathName();
    const auto stemsDir = jobDir.getChildFile ("stems");
    CHECK (stemsDir.createDirectory());

    // Legacy fixed-name stems exist with the original audio. They are the
    // fallback for caches that never recorded sourceFile (covered by the
    // existing export tests); here they are decoys for the versioned copies.
    for (const auto& stem : cache->stems)
        CHECK (writeFloatWav (stemsDir.getChildFile (stem.id + ".wav"), stem.audio, cache->sampleRate));

    // A re-blended generation publishes versioned stems and records each path
    // in sourceFile. Scale their audio so their bytes differ from the legacy
    // fixed-name stems and the copy source is unambiguous.
    for (auto& stem : cache->stems)
    {
        juce::AudioBuffer<float> versionedAudio;
        versionedAudio.makeCopyOf (stem.audio);
        versionedAudio.applyGain (0.5f);
        const auto versioned = stemsDir.getChildFile (stem.id + ".gen2token.wav");
        CHECK (writeFloatWav (versioned, versionedAudio, cache->sampleRate));
        CHECK (! (readBytes (versioned) == readBytes (stemsDir.getChildFile (stem.id + ".wav"))));
        stem.sourceFile = versioned;
    }

    const auto destination = root.getChildFile ("My Exports");
    std::vector<RenderedMixdown> exported;
    int stemsExported = 0;
    juce::String error;
    CHECK (exportMixdownsTo (*cache, destination, "My Song.wav", {}, true, exported, stemsExported, error));
    CHECK (error.isEmpty());
    CHECK (stemsExported == 4);
    CHECK (exported.empty());
    for (const auto& stem : cache->stems)
    {
        const auto copy = destination.getChildFile ("My Song - " + stem.label + ".wav");
        const auto versioned = stemsDir.getChildFile (stem.id + ".gen2token.wav");
        const auto legacy = stemsDir.getChildFile (stem.id + ".wav");
        CHECK (copy.existsAsFile());
        CHECK (readBytes (copy) == readBytes (versioned));
        CHECK (! (readBytes (copy) == readBytes (legacy)));
        const auto reader = openWav (copy);
        CHECK (reader != nullptr);
        if (reader != nullptr)
        {
            juce::AudioBuffer<float> decoded (2, 48);
            CHECK (reader->read (&decoded, 0, 48, 0, true, true));
            // The exported stem is the versioned (scaled) audio, not the
            // original in-memory samples or the legacy fixed-name file.
            for (int channel = 0; channel < 2; ++channel)
                for (int frame = 0; frame < 48; ++frame)
                    CHECK (nearlyEqual (decoded.getSample (channel, frame),
                                        sourceSample (canonicalStemIndex (stem.id), channel, frame) * 0.5f,
                                        1.0e-6f));
        }
    }
    CHECK (destination.getNumberOfChildFiles (juce::File::findFiles, "*.wav") == 4);

    // A mix alongside individual stems still renders from the in-memory audio
    // while every stem copy comes from its versioned sourceFile.
    const auto mixedDestination = root.getChildFile ("out-with-mix");
    CHECK (exportMixdownsTo (*cache, mixedDestination, "My Song.wav",
                             { recipeFor ("mix-vocals", "Vocals Only", ids ({ "vocals" })) },
                             true, exported, stemsExported, error));
    CHECK (error.isEmpty());
    CHECK (stemsExported == 4);
    CHECK (exported.size() == 1);
    if (exported.size() == 1)
    {
        CHECK (exported[0].exportedFile.existsAsFile());
        CHECK (readBytes (exported[0].exportedFile) == readBytes (exported[0].cachedFile));
        CHECK (readBytes (mixedDestination.getChildFile ("My Song - Bass.wav"))
               == readBytes (stemsDir.getChildFile ("bass.gen2token.wav")));
        CHECK (! (readBytes (exported[0].exportedFile) == readBytes (stemsDir.getChildFile ("vocals.gen2token.wav"))));
    }

    // A populated sourceFile is authoritative. If the versioned stem is
    // missing, export fails closed instead of falling back to the stale legacy
    // stems/<id>.wav that still exists for the same stem.
    auto missingSourceCache = makeCache (ids ({ "vocals", "drums", "bass", "other" }), 48, 48000.0);
    missingSourceCache->jobDir = jobDir.getFullPathName();
    missingSourceCache->stems[1].sourceFile = stemsDir.getChildFile ("drums.missinggen.wav");
    const auto missingDestination = root.getChildFile ("out-missing-source");
    std::vector<RenderedMixdown> none;
    stemsExported = -1;
    error.clear();
    CHECK (! exportMixdownsTo (*missingSourceCache, missingDestination, "My Song.wav",
                               {}, true, none, stemsExported, error));
    CHECK (error.contains ("missing"));
    CHECK (error.contains ("drums.missinggen.wav"));
    CHECK (none.empty());
    CHECK (stemsExported == 0);
    CHECK (! missingDestination.exists());

    root.deleteRecursively();
}
} // namespace

int main()
{
    testAutomaticNames();
    testMixNameNormalisation();
    testRecipeValidation();
    testAdditiveMixInMemory();
    testFloatWavOutput();
    testExportWritesStemsMixesAndDropFiles();
    testExportNormalisesMixNames();
    testExportRejectsBadPlansBeforeWriting();
    testExportUsesRecordedStemSourceFile();
    if (failures == 0)
        std::printf ("All mixdown export tests passed.\n");
    else
        std::fprintf (stderr, "%d mixdown export check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
