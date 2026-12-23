#pragma once

#include "UI/EditorBackend.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>

#include <atomic>
#include <functional>
#include <memory>

namespace stemline
{
class SeparationJob;

/** Desktop host for the shared Stemline editor.

    It owns an ordinary audio document (opened from a file or dropped on the
    window), plays the original or cached stems through the default output
    device, and runs SeparationJob with a file reader instead of ARA sample
    access. Model management, separation, export and drag-ready files all use
    the same engine code as the plug-in.
*/
class StandaloneBackend final : public EditorBackend,
                                private juce::AudioIODeviceCallback,
                                private juce::AsyncUpdater
{
public:
    using OpenFileHandler = std::function<void()>;

    StandaloneBackend();
    ~StandaloneBackend() override;

    // EditorBackend
    std::shared_ptr<Session> getSession() const override { return session; }
    bool isAraBound() const override;
    bool isStandaloneDesktop() const override { return true; }

    void startSeparation() override;
    bool startEnsembleReblend() override;
    void cancelSeparation() override;
    bool isJobRunning() const override;

    bool exportMixdownsTo (const juce::File& destinationDirectory,
                           const std::vector<mixdown::Recipe>& recipes,
                           bool includeIndividualStems,
                           std::vector<mixdown::RenderedMixdown>& renderedMixdowns,
                           int& stemsExported,
                           juce::String& error) override;
    std::vector<mixdown::RenderedMixdown> getRenderedMixdowns (juce::String* notice = nullptr) override;
    void removeRenderedMixdown (const juce::String& recipeId) override;
    juce::File getStemDropFile (const juce::String& stemId, juce::String& error) const override;

    bool requestSeekToClipFraction (float requestedFraction,
                                    float& appliedFraction,
                                    bool sendToHost,
                                    bool resumePlayback) override;
    PolledTransportCursor pollTransportCursor() const override;
    bool requestOpenAudioFile() override;

    // Desktop document / transport
    void setOpenFileHandler (OpenFileHandler handler) { openFileHandler = std::move (handler); }
    bool openAudioFile (const juce::File& file, juce::String& error);
    bool hasAudio() const noexcept;
    bool isPlaying() const noexcept;
    void togglePlayback();
    void stopPlayback();
    double getPositionSeconds() const noexcept;
    double getDurationSeconds() const noexcept;
    juce::String getLoadedFileName() const;
    juce::String getDeviceStatusMessage() const;
    static bool isSupportedAudioFile (const juce::File& file);

private:
    struct SourceDocument
    {
        juce::AudioBuffer<float> audio;
        double sampleRate = 48000.0;
        double originalSampleRate = 44100.0;
        juce::int64 originalFrameCount = 0;
    };

    // AudioIODeviceCallback
    void audioDeviceIOCallbackWithContext (const float* const* inputChannelData,
                                           int numInputChannels,
                                           float* const* outputChannelData,
                                           int numOutputChannels,
                                           int numSamples,
                                           const juce::AudioIODeviceCallbackContext& context) override;
    void audioDeviceAboutToStart (juce::AudioIODevice* device) override;
    void audioDeviceStopped() override;
    void handleAsyncUpdate() override { reconfigurePlaybackDevice(); }
    void preparePlaybackDevice();
    void reconfigurePlaybackDevice();

    std::shared_ptr<Session> session;
    std::unique_ptr<SeparationJob> activeJob;
    mixdown::RenderedMixdownLibrary renderedMixdownLibrary;

    juce::AudioFormatManager formatManager;
    juce::AudioDeviceManager deviceManager;
    juce::CriticalSection documentLock;
    std::shared_ptr<const SourceDocument> sourceDocument;
    juce::File sourceFile;
    std::atomic<double> renderSampleRate { 48000.0 };
    std::atomic<double> deviceSampleRate { 0.0 };
    std::atomic<bool> deviceRateUnsupported { false };
    std::atomic<bool> deviceReconfigurePending { false };
    juce::uint64 sourceWaveformToken = 0;

    // Bit 0 is the playing flag; the remaining bits hold the sample position.
    std::atomic<juce::uint64> transportState { 0 };

    OpenFileHandler openFileHandler;
};
} // namespace stemline
