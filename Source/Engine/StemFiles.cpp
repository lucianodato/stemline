#include "Engine/StemFiles.h"

#if JUCE_MAC || JUCE_LINUX
 #include <unistd.h>
#endif

namespace stemline::stemfiles
{
juce::String safeFileComponent (const juce::String& text, const juce::String& fallback)
{
    auto cleaned = text.retainCharacters ("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-().").trim();
    return cleaned.isNotEmpty() ? cleaned : fallback;
}

juce::String stemWavFileName (const juce::String& clipName, const juce::String& stemLabel)
{
    const auto clip = safeFileComponent (juce::File (clipName).getFileNameWithoutExtension(), "Clip");
    const auto label = safeFileComponent (stemLabel, "Stem");
    return clip + " - " + label + ".wav";
}

bool prepareStemDropFile (const juce::File& cachedStemFile,
                          const juce::File& dropDirectory,
                          const juce::String& clipName,
                          const juce::String& stemLabel,
                          juce::File& dropFile,
                          juce::String& error)
{
    dropFile = juce::File();
    if (! cachedStemFile.existsAsFile())
    {
        error = "A cached stem is missing: " + cachedStemFile.getFullPathName();
        return false;
    }
    if (! dropDirectory.isDirectory() && ! dropDirectory.createDirectory())
    {
        error = "Could not open the drag folder " + dropDirectory.getFullPathName();
        return false;
    }

    const auto target = dropDirectory.getChildFile (stemWavFileName (clipName, stemLabel));
    if (target.exists() && ! target.deleteFile())
    {
        error = "Could not refresh the drag file " + target.getFullPathName();
        return false;
    }

#if JUCE_MAC || JUCE_LINUX
    // Application Support and its jobs live on one volume, so this is a
    // constant-time second directory entry, not an export or disk copy.
    if (::link (cachedStemFile.getFullPathName().toRawUTF8(), target.getFullPathName().toRawUTF8()) == 0)
    {
        dropFile = target;
        return true;
    }
#endif

    if (! cachedStemFile.copyFileTo (target))
    {
        error = "Could not prepare " + target.getFileName() + " for dragging";
        return false;
    }
    dropFile = target;
    return true;
}
}
