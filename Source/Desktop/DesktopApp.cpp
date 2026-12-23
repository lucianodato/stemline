#include "Desktop/StandaloneBackend.h"
#include "UI/StemlineEditor.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <juce_gui_extra/juce_gui_extra.h>

namespace stemline
{
namespace
{
    juce::String formatTime (double seconds)
    {
        seconds = juce::jmax (0.0, seconds);
        const auto tenths = static_cast<long long> (std::llround (seconds * 10.0));
        const auto minutes = tenths / 600;
        const auto secs = (tenths / 10) % 60;
        return juce::String (minutes).paddedLeft ('0', 2) + ":"
             + juce::String (secs).paddedLeft ('0', 2) + "."
             + juce::String (tenths % 10);
    }

    class TransportBar final : public juce::Component
    {
    public:
        explicit TransportBar (StandaloneBackend& backendIn)
            : backend (backendIn)
        {
            openButton.setButtonText ("Open audio...");
            openButton.setTooltip ("Open a WAV, AIFF, FLAC or MP3 file (you can also drop one on the window)");
            openButton.onClick = [this]
            {
                if (onOpen != nullptr)
                    onOpen();
            };
            addAndMakeVisible (openButton);

            playButton.setButtonText ("Play");
            playButton.setTooltip ("Play or stop the original or the separated stems");
            playButton.onClick = [this] { backend.togglePlayback(); updateState(); };
            addAndMakeVisible (playButton);

            fileLabel.setColour (juce::Label::textColourId, juce::Colour (0xffe2e5e9));
            fileLabel.setFont (juce::Font (juce::FontOptions ("Helvetica Neue", "Bold", 13.0f)));
            fileLabel.setJustificationType (juce::Justification::centredLeft);
            fileLabel.setText ("Open or drop an audio file to begin", juce::dontSendNotification);
            addAndMakeVisible (fileLabel);

            timeLabel.setColour (juce::Label::textColourId, juce::Colour (0xff939ca6));
            timeLabel.setFont (juce::Font (juce::FontOptions ("Menlo", "Regular", 11.0f)));
            timeLabel.setJustificationType (juce::Justification::centredRight);
            timeLabel.setText ("00:00.0 / 00:00.0", juce::dontSendNotification);
            addAndMakeVisible (timeLabel);

            styleButton (openButton);
            styleButton (playButton);
        }

        std::function<void()> onOpen;
        std::function<void (const juce::File&)> onFileDropped;

        void setStatus (const juce::String& text, bool isError)
        {
            status = text;
            statusIsError = isError;
            updateState();
        }

        void updateState()
        {
            const auto info = backend.getSession()->getClipInfo();
            if (status.isNotEmpty())
            {
                fileLabel.setColour (juce::Label::textColourId, statusIsError ? juce::Colour (0xffe07872)
                                                                               : juce::Colour (0xff68b79f));
                fileLabel.setText (status, juce::dontSendNotification);
            }
            else if (info.valid)
            {
                const auto loaded = backend.getLoadedFileName();
                fileLabel.setColour (juce::Label::textColourId, juce::Colour (0xffe2e5e9));
                fileLabel.setText (loaded.isNotEmpty() ? loaded : info.name, juce::dontSendNotification);
            }
            else
            {
                fileLabel.setColour (juce::Label::textColourId, juce::Colour (0xffe2e5e9));
                fileLabel.setText ("Open or drop an audio file to begin", juce::dontSendNotification);
            }
            playButton.setEnabled (info.valid);
            playButton.setButtonText (backend.isPlaying() ? "Pause" : "Play");
            timeLabel.setText (formatTime (backend.getPositionSeconds()) + "  /  "
                                   + formatTime (backend.getDurationSeconds()),
                               juce::dontSendNotification);
            repaint();
        }

        void resized() override
        {
            auto bounds = getLocalBounds().reduced (12, 6);
            openButton.setBounds (bounds.removeFromLeft (112));
            bounds.removeFromLeft (8);
            playButton.setBounds (bounds.removeFromLeft (72));
            bounds.removeFromLeft (12);
            timeLabel.setBounds (bounds.removeFromRight (142));
            bounds.removeFromRight (8);
            fileLabel.setBounds (bounds);
        }

        void paint (juce::Graphics& g) override
        {
            g.fillAll (juce::Colour (0xff1b1e22));
            g.setColour (juce::Colour (0xff2a3037));
            g.fillRect (0, getHeight() - 1, getWidth(), 1);
        }

    private:
        void styleButton (juce::TextButton& button)
        {
            button.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff272c32));
            button.setColour (juce::TextButton::buttonOnColourId, juce::Colour (0xff31373e));
            button.setColour (juce::TextButton::textColourOffId, juce::Colour (0xffe2e5e9));
            button.setColour (juce::TextButton::textColourOnId, juce::Colour (0xffe2e5e9));
        }

        StandaloneBackend& backend;
        juce::TextButton openButton, playButton;
        juce::Label fileLabel, timeLabel;
        juce::String status;
        bool statusIsError = false;
    };

    class DesktopShell final : public juce::Component,
                               public juce::FileDragAndDropTarget,
                               private juce::Timer
    {
    public:
        DesktopShell()
            : editor (backend),
              transport (backend)
        {
            addAndMakeVisible (transport);
            addAndMakeVisible (editor);
            transport.onOpen = [this] { chooseAudioFile(); };
            backend.setOpenFileHandler ([this] { chooseAudioFile(); });
            startTimerHz (20);
            setOpaque (true);
        }

        ~DesktopShell() override
        {
            stopTimer();
            backend.setOpenFileHandler ({});
        }

        void openAudioFile (const juce::File& file)
        {
            transport.setStatus ({}, false);
            juce::String error;
            if (! backend.openAudioFile (file, error))
            {
                transport.setStatus (error, true);
                juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon,
                                                        "Could not open audio", error);
                return;
            }
            transport.setStatus ({}, false);
            transport.updateState();
            repaint();
        }

        void resized() override
        {
            auto bounds = getLocalBounds();
            transport.setBounds (bounds.removeFromTop (46));
            editor.setBounds (bounds);
        }

        void paint (juce::Graphics& g) override
        {
            g.fillAll (juce::Colour (0xff141619));
        }

        void paintOverChildren (juce::Graphics& g) override
        {
            if (dragOver)
            {
                const auto area = getLocalBounds().toFloat().reduced (12.0f, 58.0f);
                g.setColour (juce::Colour (0xff69accb).withAlpha (0.16f));
                g.fillRoundedRectangle (area, 8.0f);
                g.setColour (juce::Colour (0xff69accb));
                g.drawRoundedRectangle (area, 8.0f, 1.5f);
                g.setFont (juce::Font (juce::FontOptions ("Helvetica Neue", "Bold", 18.0f)));
                g.drawText ("Drop audio to open", getLocalBounds(), juce::Justification::centred, false);
            }
        }

        // FileDragAndDropTarget
        bool isInterestedInFileDrag (const juce::StringArray& files) override
        {
            for (const auto& path : files)
                if (StandaloneBackend::isSupportedAudioFile (juce::File (path)))
                    return true;
            return false;
        }

        void fileDragEnter (const juce::StringArray&, int, int) override
        {
            dragOver = true;
            repaint();
        }

        void fileDragExit (const juce::StringArray&) override
        {
            dragOver = false;
            repaint();
        }

        void filesDropped (const juce::StringArray& files, int, int) override
        {
            dragOver = false;
            repaint();
            for (const auto& path : files)
            {
                const auto file = juce::File (path);
                if (StandaloneBackend::isSupportedAudioFile (file))
                {
                    openAudioFile (file);
                    break;
                }
            }
        }

    private:
        void chooseAudioFile()
        {
            if (chooser != nullptr)
                return;
            if (backend.getDeviceStatusMessage().isEmpty())
                transport.setStatus ({}, false);
            auto initial = juce::File::getSpecialLocation (juce::File::userMusicDirectory);
            if (! initial.isDirectory())
                initial = juce::File::getSpecialLocation (juce::File::userHomeDirectory);
            chooser = std::make_unique<juce::FileChooser> ("Open audio file", initial,
                                                           "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.m4a;*.ogg");
            juce::Component::SafePointer<DesktopShell> safeThis (this);
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                  [safeThis] (const juce::FileChooser& fc)
                                  {
                                      if (safeThis == nullptr)
                                          return;
                                      const auto file = fc.getResult();
                                      juce::MessageManager::callAsync ([safeThis]
                                      {
                                          if (safeThis != nullptr)
                                              safeThis->chooser.reset();
                                      });
                                      if (file.existsAsFile())
                                          safeThis->openAudioFile (file);
                                  });
        }

        void timerCallback() override
        {
            const auto deviceProblem = backend.getDeviceStatusMessage();
            if (deviceProblem.isNotEmpty())
            {
                showingDeviceProblem = true;
                transport.setStatus (deviceProblem, true);
            }
            else if (showingDeviceProblem)
            {
                showingDeviceProblem = false;
                transport.setStatus ({}, false);
            }
            transport.updateState();
        }

        StandaloneBackend backend;
        StemlineEditorView editor;
        TransportBar transport;
        std::unique_ptr<juce::FileChooser> chooser;
        bool dragOver = false;
        bool showingDeviceProblem = false;
    };

    class MainWindow final : public juce::DocumentWindow
    {
    public:
        MainWindow (const juce::String& name, DesktopShell& shell)
            : juce::DocumentWindow (name, juce::Colour (0xff141619), juce::DocumentWindow::allButtons)
        {
            setUsingNativeTitleBar (true);
            setContentNonOwned (&shell, true);
            setResizable (true, true);
            setResizeLimits (900, 720, 1800, 1240);
            centreWithSize (1080, 800);
            setVisible (true);
        }

        void closeButtonPressed() override
        {
            juce::JUCEApplication::getInstance()->systemRequestedQuit();
        }
    };
}

class StemlineDesktopApplication final : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override { return "Stemline"; }
    const juce::String getApplicationVersion() override { return JUCE_APPLICATION_VERSION_STRING; }
    bool moreThanOneInstanceAllowed() override { return true; }

    void initialise (const juce::String& commandLine) override
    {
        shell = std::make_unique<DesktopShell>();
        mainWindow = std::make_unique<MainWindow> ("Stemline", *shell);
        const auto file = juce::File::getCurrentWorkingDirectory().getChildFile (commandLine.unquoted().trim());
        if (commandLine.isNotEmpty() && file.existsAsFile())
            shell->openAudioFile (file);
    }

    void shutdown() override
    {
        mainWindow.reset();
        shell.reset();
    }

    void systemRequestedQuit() override
    {
        quit();
    }

    void anotherInstanceStarted (const juce::String& commandLine) override
    {
        if (shell != nullptr)
        {
            const auto file = juce::File::getCurrentWorkingDirectory().getChildFile (commandLine.unquoted().trim());
            if (commandLine.isNotEmpty() && file.existsAsFile())
                shell->openAudioFile (file);
        }
    }

private:
    std::unique_ptr<DesktopShell> shell;
    std::unique_ptr<MainWindow> mainWindow;
};
} // namespace stemline

START_JUCE_APPLICATION (stemline::StemlineDesktopApplication)
