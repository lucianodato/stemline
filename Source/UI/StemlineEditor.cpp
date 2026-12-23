#include "UI/StemlineEditor.h"

#include "AppPaths.h"
#include "Engine/EnsembleMixer.h"
#include "Engine/MixdownExporter.h"
#include "Engine/PlaybackAnchor.h"
#include "ModelCatalog.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>

namespace stemline
{
namespace
{
// Restrained graphite palette shared by the editor, track lanes and model tabs.
// One cool blue accent marks selection/activity; per-stem hues are reserved
// for signal identity and use the muted range common in audio meters.
const juce::Colour bgDeep        { 0xff141619 };
const juce::Colour bgTop         { 0xff1a1d21 };
const juce::Colour panel         { 0xff1b1e22 };
const juce::Colour panelRaised   { 0xff23272c };
const juce::Colour rowBackground { 0xff202429 };
const juce::Colour border        { 0xff343a42 };
const juce::Colour borderSoft    { 0xff2a3037 };
const juce::Colour textPrimary   { 0xffe2e5e9 };
const juce::Colour textSecondary { 0xff939ca6 };
const juce::Colour coral         { 0xff69accb }; // active accent (cool blue)
const juce::Colour amber         { 0xffd2a657 }; // warning / mute engaged
const juce::Colour mint          { 0xff68b79f }; // success / ready
const juce::Colour errorRed      { 0xffe07872 };
const juce::Colour controlFill   { 0xff272c32 };
const juce::Colour controlHover  { 0xff31373e };
const juce::Colour editorBed     { 0xff121417 };
const juce::Colour gridLine      { 0xff24292f };

juce::Font uiFont (float size, bool bold = false)
{
    return juce::Font (juce::FontOptions ("Helvetica Neue", bold ? "Bold" : "Regular", size));
}

juce::Font monoFont (float size)
{
    return juce::Font (juce::FontOptions ("Menlo", "Regular", size));
}

juce::Colour stemColour (const juce::String& id)
{
    if (id == "vocals")       return juce::Colour (0xffdd7c76);
    if (id == "drums")        return juce::Colour (0xffd6ab62);
    if (id == "bass")         return juce::Colour (0xff62b89d);
    if (id == "other")        return juce::Colour (0xff8d9bd1);
    if (id == "guitar")       return juce::Colour (0xffcb8eb2);
    if (id == "piano")        return juce::Colour (0xff72add0);
    if (id == "kick")         return juce::Colour (0xffe28b5b);
    if (id == "snare")        return juce::Colour (0xffe8c66a);
    if (id == "toms")         return juce::Colour (0xffb48bd8);
    if (id == "hh")           return juce::Colour (0xff5fc7c0);
    if (id == "ride")         return juce::Colour (0xffa7c46b);
    if (id == "crash")        return juce::Colour (0xff6caee8);
    if (id == "instrumental") return juce::Colour (0xffa4adb7);
    if (id == "noreverb")     return juce::Colour (0xff74c9b5);
    if (id == "reverb")       return juce::Colour (0xffb893d9);
    if (id == "dry")          return juce::Colour (0xff9ed07e);
    if (id == "noise")        return juce::Colour (0xffa594ab);
    return textSecondary;
}

/** Each waveform uses the same signal colour as its integrated channel strip.
    The original mix is deliberately neutral so predicted stems stand out.
*/
juce::Colour waveformColour (const juce::String& id)
{
    if (id == "mix")
        return juce::Colour (0xffc3cbd3);
    return stemColour (id);
}

juce::String formatDuration (double seconds)
{
    const auto total = juce::jmax<long long> (0, static_cast<long long> (std::llround (seconds)));
    const auto hours = total / 3600;
    const auto minutes = (total % 3600) / 60;
    const auto secs = total % 60;
    if (hours > 0)
        return juce::String (hours) + ":" + juce::String (minutes).paddedLeft ('0', 2) + ":" + juce::String (secs).paddedLeft ('0', 2);
    return juce::String (minutes).paddedLeft ('0', 2) + ":" + juce::String (secs).paddedLeft ('0', 2);
}

juce::String rulerLabel (double seconds, double duration, double step)
{
    seconds = juce::jmax (0.0, seconds);
    if (duration < 10.0 && step < 0.999)
    {
        const auto tenths = static_cast<long long> (std::llround (seconds * 10.0));
        return juce::String (tenths / 600) + ":" + juce::String ((tenths / 10) % 60).paddedLeft ('0', 2)
             + "." + juce::String (tenths % 10);
    }
    const auto total = static_cast<long long> (std::llround (seconds));
    if (duration >= 3600.0)
        return juce::String (total / 3600) + ":" + juce::String ((total % 3600) / 60).paddedLeft ('0', 2)
             + ":" + juce::String (total % 60).paddedLeft ('0', 2);
    return juce::String (total / 60) + ":" + juce::String (total % 60).paddedLeft ('0', 2);
}

juce::String firstLine (const juce::String& text)
{
    return text.upToFirstOccurrenceOf ("\n", false, false).trim();
}

void drawPanel (juce::Graphics& g, juce::Rectangle<float> bounds, juce::Colour fill, float radius = 4.0f, juce::Colour stroke = border)
{
    g.setColour (fill);
    g.fillRoundedRectangle (bounds, radius);
    if (! stroke.isTransparent())
    {
        g.setColour (stroke);
        g.drawRoundedRectangle (bounds.reduced (0.5f), radius, 1.0f);
    }
}

/** Flat, rounded button with a deliberately small set of visual states. */
class PillButton final : public juce::Button
{
public:
    enum class Style { Primary, Secondary, Ghost, Danger };

    PillButton (const juce::String& label, Style initialStyle = Style::Secondary)
        : juce::Button (label), style (initialStyle)
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void setStyle (Style newStyle)
    {
        if (style != newStyle)
        {
            style = newStyle;
            repaint();
        }
    }

    void setHighlighted (bool shouldHighlight)
    {
        if (highlighted != shouldHighlight)
        {
            highlighted = shouldHighlight;
            repaint();
        }
    }

    void setButtonLabel (const juce::String& label)
    {
        if (getButtonText() != label)
            setButtonText (label);
    }

    void paintButton (juce::Graphics& g, bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        constexpr float radius = 3.5f;
        juce::Colour fill, outline, foreground;
        auto bold = false;

        switch (style)
        {
            case Style::Primary:
                fill = shouldDrawButtonAsHighlighted ? juce::Colour (0xff79b9d5) : juce::Colour (0xff5ca2c2);
                outline = shouldDrawButtonAsHighlighted ? juce::Colour (0xff9bd1e7) : juce::Colour (0xff75b5d0);
                foreground = juce::Colour (0xff101416);
                bold = true;
                break;
            case Style::Secondary:
                fill = highlighted ? juce::Colour (0xff32414b) : (shouldDrawButtonAsHighlighted ? controlHover : controlFill);
                outline = highlighted ? juce::Colour (0xff6da8c2) : juce::Colour (0xff414952);
                foreground = highlighted ? juce::Colour (0xffd3edf7) : textPrimary;
                break;
            case Style::Ghost:
                fill = shouldDrawButtonAsHighlighted ? controlHover : juce::Colour (0xff20252a);
                outline = juce::Colour (0xff3a4149);
                foreground = textSecondary;
                break;
            case Style::Danger:
                fill = shouldDrawButtonAsHighlighted ? juce::Colour (0xff713d3d) : juce::Colour (0xff5a3335);
                outline = juce::Colour (0xff9a5858);
                foreground = juce::Colour (0xfff2d4d2);
                break;
        }

        if (shouldDrawButtonAsDown)
            fill = fill.darker (0.12f);
        if (! isEnabled())
        {
            fill = fill.withMultipliedAlpha (0.58f);
            outline = outline.withMultipliedAlpha (0.50f);
            foreground = foreground.withMultipliedAlpha (0.42f);
        }

        g.setColour (fill);
        g.fillRoundedRectangle (bounds, radius);
        g.setColour (outline);
        g.drawRoundedRectangle (bounds, radius, 1.0f);
        g.setColour (foreground);
        g.setFont (uiFont (bounds.getHeight() >= 40.0f ? 12.1f : 11.3f, bold));
        g.drawFittedText (getButtonText(), getLocalBounds().reduced (6, 0), juce::Justification::centred, 1, 0.8f);

        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.55f));
            g.drawRoundedRectangle (getLocalBounds().toFloat().reduced (2.0f), 2.5f, 1.0f);
        }
    }

private:
    Style style = Style::Secondary;
    bool highlighted = false;
};

class MiniToggleButton final : public juce::Button
{
public:
    MiniToggleButton (const juce::String& label, juce::Colour onColour)
        : juce::Button (label), activeColour (onColour)
    {
        setClickingTogglesState (true);
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        const auto on = getToggleState();
        auto fill = on ? activeColour : juce::Colour (0xff272c32);
        if (hovered) fill = on ? fill.brighter (0.08f) : controlHover;
        if (down) fill = fill.darker (0.10f);
        if (! isEnabled())
            fill = fill.withMultipliedAlpha (0.5f);
        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 3.0f);
        g.setColour (on ? activeColour.brighter (0.20f) : juce::Colour (0xff434b54));
        g.drawRoundedRectangle (bounds, 3.0f, 1.0f);
        g.setColour (on ? juce::Colour (0xff15181b) : textSecondary.withAlpha (isEnabled() ? 0.95f : 0.5f));
        g.setFont (uiFont (10.6f, true));
        g.drawText (getButtonText(), getLocalBounds(), juce::Justification::centred, false);
    }

    void setOnColour (juce::Colour colour)
    {
        if (activeColour != colour)
        {
            activeColour = colour;
            repaint();
        }
    }

private:
    juce::Colour activeColour;
};

/** A compact vertical channel fader. Range -60 dB to +6 dB, double-click
    resets to unity. The bottom of the range is true silence. Its narrow
    footprint leaves the horizontal lane width to the waveform.
*/
class LevelFader final : public juce::Component
{
public:
    std::function<void (float)> onGainDb;

    explicit LevelFader (const juce::String& trackName)
    {
        setWantsKeyboardFocus (true);
        setMouseCursor (juce::MouseCursor::DraggingHandCursor);
        // Expose a track-specific name even though the lane legend and dB
        // readout are painted by surrounding components.
        const auto name = trackName.isNotEmpty() ? trackName : juce::String ("Stem");
        setTitle (name + " level");
        setDescription (name + " level in decibels, from -60 dB to +6 dB");
        setHelpText ("Arrow keys adjust the level. Return or double-click resets to 0 dB. The bottom of the range is silence.");
    }

    void setGainLinear (float linear)
    {
        const float db = linear <= 1.0e-5f ? minDb : juce::jlimit (minDb, maxDb, Session::gainToDecibels (linear));
        const auto value = normalizedForDb (db);
        if (std::abs (value - normalized) > 0.0002f)
        {
            normalized = value;
            repaint();
            if (auto* handler = getAccessibilityHandler())
                handler->notifyAccessibilityEvent (juce::AccessibilityEvent::valueChanged);
        }
    }

    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat();
        const auto railX = bounds.getCentreX();
        const auto y0 = pad;
        const auto y1 = juce::jmax (y0 + 1.0f, bounds.getHeight() - pad);
        const auto travel = y1 - y0;
        const auto enabledAlpha = isEnabled() ? 1.0f : 0.45f;
        const juce::Rectangle<float> track (railX - 2.0f, y0, 4.0f, travel);
        g.setColour (juce::Colour (0xff0e1114).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (track, 2.0f);
        g.setColour (juce::Colour (0xff343a41).withMultipliedAlpha (enabledAlpha));
        g.drawRoundedRectangle (track.reduced (0.5f), 1.5f, 1.0f);

        // Small scale ticks beside the rail, with unity slightly brighter.
        const auto tickX = railX + 7.0f;
        for (const auto db : { -48.0f, -36.0f, -24.0f, -12.0f })
        {
            const auto y = y0 + travel * (1.0f - normalizedForDb (db));
            g.setColour (textSecondary.withAlpha (0.20f * enabledAlpha));
            g.fillRect (tickX, y - 0.5f, 2.0f, 1.0f);
        }
        const auto zeroY = y0 + travel * (1.0f - normalizedForDb (0.0f));
        g.setColour (textSecondary.withAlpha (0.52f * enabledAlpha));
        g.fillRect (tickX, zeroY - 0.5f, 3.5f, 1.0f);

        const auto thumbY = y0 + travel * (1.0f - normalized);
        if (thumbY < y1 - 0.5f)
        {
            g.setColour (accent.withMultipliedBrightness (0.74f).withMultipliedAlpha (0.88f * enabledAlpha));
            g.fillRoundedRectangle (juce::Rectangle<float> (track.getX() + 0.5f, thumbY, track.getWidth() - 1.0f,
                                                             juce::jmax (0.5f, y1 - thumbY)), 1.5f);
        }
        const juce::Rectangle<float> thumb (railX - 6.0f, thumbY - 9.0f, 12.0f, 18.0f);
        g.setColour (juce::Colour (0xff0b0d0f).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (thumb.translated (0.0f, 1.0f), 2.5f);
        g.setColour (juce::Colour (0xffc8cfd6).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (thumb, 2.5f);
        g.setColour (juce::Colour (0xff6d7781).withMultipliedAlpha (enabledAlpha));
        g.drawRoundedRectangle (thumb.reduced (0.5f), 2.0f, 1.0f);
        g.setColour (juce::Colour (0xff3d454d).withMultipliedAlpha (enabledAlpha));
        g.fillRect (thumb.getX() + 3.0f, thumbY - 0.5f, 6.0f, 1.0f);
        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.5f));
            g.drawRoundedRectangle (bounds.reduced (1.0f), 2.5f, 1.0f);
        }
    }

    void setAccent (juce::Colour colour) { accent = colour; repaint(); }

    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::leftKey || key == juce::KeyPress::downKey)
        {
            setFromNormalized (normalized - keyStepNormalized);
            return true;
        }
        if (key == juce::KeyPress::rightKey || key == juce::KeyPress::upKey)
        {
            setFromNormalized (normalized + keyStepNormalized);
            return true;
        }
        if (key == juce::KeyPress::returnKey || key == juce::KeyPress::backspaceKey)
        {
            setFromNormalized (normalizedForDb (0.0f));
            return true;
        }
        return false;
    }

    void mouseDown (const juce::MouseEvent& event) override
    {
        grabKeyboardFocus();
        setFromY (event.position.y);
    }
    void mouseDrag (const juce::MouseEvent& event) override { setFromY (event.position.y); }
    void mouseDoubleClick (const juce::MouseEvent&) override { setFromNormalized (normalizedForDb (0.0f)); }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        const auto direction = wheel.isReversed ? -1.0f : 1.0f;
        setFromNormalized (normalized + direction * wheel.deltaY * 0.28f);
    }
    void focusGained (juce::Component::FocusChangeType) override { repaint(); }
    void focusLost (juce::Component::FocusChangeType) override { repaint(); }

private:
    class FaderValueInterface final : public juce::AccessibilityValueInterface
    {
    public:
        explicit FaderValueInterface (LevelFader& faderToControl) : fader (faderToControl) {}

        bool isReadOnly() const override { return ! fader.isEnabled(); }
        double getCurrentValue() const override { return static_cast<double> (fader.currentDb()); }
        juce::String getCurrentValueAsString() const override { return fader.currentDbText(); }

        void setValue (double newValue) override
        {
            if (! fader.isEnabled())
                return;
            fader.setFromDecibels (static_cast<float> (newValue));
        }

        void setValueAsString (const juce::String& newValue) override
        {
            if (! fader.isEnabled())
                return;
            fader.setFromText (newValue);
        }

        juce::AccessibilityValueInterface::AccessibleValueRange getRange() const override
        {
            return { { static_cast<double> (minDb), static_cast<double> (maxDb) },
                     static_cast<double> (keyStepNormalized) * static_cast<double> (maxDb - minDb) };
        }

    private:
        LevelFader& fader;
    };

    class FaderAccessibilityHandler final : public juce::AccessibilityHandler
    {
    public:
        explicit FaderAccessibilityHandler (LevelFader& faderToWrap)
            : juce::AccessibilityHandler (faderToWrap,
                                          juce::AccessibilityRole::slider,
                                          juce::AccessibilityActions{},
                                          juce::AccessibilityHandler::Interfaces { std::make_unique<FaderValueInterface> (faderToWrap) })
        {}
    };

    static float normalizedForDb (float db) { return juce::jlimit (0.0f, 1.0f, (db - minDb) / (maxDb - minDb)); }
    float currentDb() const noexcept { return minDb + normalized * (maxDb - minDb); }
    juce::String currentDbText() const
    {
        if (normalized <= silenceThreshold)
            return "-inf dB";
        const auto db = currentDb();
        return (db > 0.05f ? "+" : "") + juce::String (db, 1) + " dB";
    }
    void setFromDecibels (float db)
    {
        setFromNormalized (normalizedForDb (juce::jlimit (minDb, maxDb, db)));
    }
    void setFromText (const juce::String& text)
    {
        const auto trimmed = text.trim().toLowerCase();
        if (trimmed.isEmpty())
            return;
        if (trimmed.contains ("inf") || trimmed.contains ("silence"))
        {
            setFromNormalized (0.0f);
            return;
        }
        setFromDecibels (static_cast<float> (trimmed.retainCharacters ("-+0123456789.").getDoubleValue()));
    }
    void setFromY (float y)
    {
        const auto travel = juce::jmax (1.0f, static_cast<float> (getHeight()) - 2.0f * pad);
        setFromNormalized (1.0f - (y - pad) / travel);
    }
    void setFromNormalized (float value)
    {
        const auto next = juce::jlimit (0.0f, 1.0f, value);
        const auto changed = std::abs (next - normalized) > 0.00001f;
        normalized = next;
        const auto db = currentDb();
        if (onGainDb)
            onGainDb (normalized <= silenceThreshold ? -120.0f : db);
        repaint();
        if (changed)
            if (auto* handler = getAccessibilityHandler())
                handler->notifyAccessibilityEvent (juce::AccessibilityEvent::valueChanged);
    }

    static constexpr float minDb = -60.0f;
    static constexpr float maxDb = 6.0f;
    static constexpr float keyStepNormalized = 0.012f;
    static constexpr float silenceThreshold = 0.0005f;
    static constexpr float pad = 10.0f;
    float normalized = normalizedForDb (0.0f);
    juce::Colour accent = coral;
};

std::unique_ptr<juce::AccessibilityHandler> LevelFader::createAccessibilityHandler()
{
    return std::make_unique<FaderAccessibilityHandler> (*this);
}

/** Horizontal additive-mix control for the Ensemble tab. Its value is the
    share of model B: the left end is model A alone, the right end is model B
    alone and double-clicking returns to an equal 50 / 50 blend.
*/
class MixSlider final : public juce::Component
{
public:
    std::function<void (float)> onMixChanged;

    MixSlider()
    {
        setMouseCursor (juce::MouseCursor::DraggingHandCursor);
        setWantsKeyboardFocus (true);
        setName ("Ensemble mix amount");
        setTitle ("Ensemble mix");
        setDescription ("Share of model B in the additive blend; 50 percent is equal");
        setHelpText ("Use the Left and Right arrow keys to change the blend. Return or double-click resets to an equal 50 / 50 mix.");
    }

    void setMix (float mix)
    {
        const auto value = clampEnsembleMix (mix);
        if (std::abs (value - displayed) > 0.0002f)
        {
            displayed = value;
            repaint();
        }
    }

    float getMix() const noexcept { return displayed; }

    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat();
        const auto x0 = pad;
        const auto x1 = juce::jmax (x0 + 1.0f, bounds.getWidth() - pad);
        const auto centreY = bounds.getCentreY();
        const auto enabledAlpha = isEnabled() ? 1.0f : 0.45f;
        const juce::Rectangle<float> rail (x0, centreY - 2.0f, x1 - x0, 4.0f);
        g.setColour (juce::Colour (0xff0e1114).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (rail, 2.0f);
        g.setColour (juce::Colour (0xff343a41).withMultipliedAlpha (enabledAlpha));
        g.drawRoundedRectangle (rail.reduced (0.5f), 1.5f, 1.0f);

        // Quarter ticks around the equal-blend centre mark.
        for (const auto fraction : { 0.25f, 0.5f, 0.75f })
        {
            const auto x = x0 + (x1 - x0) * fraction;
            g.setColour (textSecondary.withAlpha ((fraction == 0.5f ? 0.46f : 0.22f) * enabledAlpha));
            g.fillRect (x - 0.5f, centreY - 6.0f, 1.0f, fraction == 0.5f ? 12.0f : 8.0f);
        }

        const auto thumbX = x0 + (x1 - x0) * displayed;
        if (thumbX > x0 + 0.5f)
        {
            g.setColour (coral.withMultipliedBrightness (0.74f).withMultipliedAlpha (0.84f * enabledAlpha));
            g.fillRoundedRectangle (juce::Rectangle<float> (x0, centreY - 1.5f, thumbX - x0, 3.0f), 1.5f);
        }
        const juce::Rectangle<float> thumb (thumbX - 6.0f, centreY - 9.0f, 12.0f, 18.0f);
        g.setColour (juce::Colour (0xff0b0d0f).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (thumb.translated (0.0f, 1.0f), 2.5f);
        g.setColour (juce::Colour (0xffc8cfd6).withMultipliedAlpha (enabledAlpha));
        g.fillRoundedRectangle (thumb, 2.5f);
        g.setColour (juce::Colour (0xff6d7781).withMultipliedAlpha (enabledAlpha));
        g.drawRoundedRectangle (thumb.reduced (0.5f), 2.0f, 1.0f);
        g.setColour (juce::Colour (0xff3d454d).withMultipliedAlpha (enabledAlpha));
        g.fillRect (thumbX - 0.5f, centreY - 3.0f, 1.0f, 6.0f);
        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.5f));
            g.drawRoundedRectangle (bounds.reduced (1.0f), 2.5f, 1.0f);
        }
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::leftKey || key == juce::KeyPress::downKey)
        {
            adjustBy (-0.01f);
            return true;
        }
        if (key == juce::KeyPress::rightKey || key == juce::KeyPress::upKey)
        {
            adjustBy (0.01f);
            return true;
        }
        if (key == juce::KeyPress::returnKey || key == juce::KeyPress::backspaceKey)
        {
            setFromNormalized (0.5f);
            return true;
        }
        return false;
    }

    void mouseDown (const juce::MouseEvent& event) override
    {
        grabKeyboardFocus();
        setFromX (event.position.x);
    }
    void mouseDrag (const juce::MouseEvent& event) override { setFromX (event.position.x); }
    void mouseDoubleClick (const juce::MouseEvent&) override { setFromNormalized (0.5f); }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        const auto direction = wheel.isReversed ? -1.0f : 1.0f;
        adjustBy (direction * wheel.deltaY * 0.20f);
    }
    void focusGained (juce::Component::FocusChangeType) override { repaint(); }
    void focusLost (juce::Component::FocusChangeType) override { repaint(); }

    std::unique_ptr<juce::AccessibilityHandler> createAccessibilityHandler() override;

private:
    class MixValueInterface final : public juce::AccessibilityValueInterface
    {
    public:
        explicit MixValueInterface (MixSlider& sliderToControl) : slider (sliderToControl) {}

        bool isReadOnly() const override { return ! slider.isEnabled(); }
        double getCurrentValue() const override { return static_cast<double> (slider.getMix()); }
        juce::String getCurrentValueAsString() const override { return formatEnsembleSplit (slider.getMix()); }

        void setValue (double newValue) override
        {
            if (slider.isEnabled())
                slider.setFromNormalized (static_cast<float> (newValue));
        }

        void setValueAsString (const juce::String& newValue) override
        {
            if (slider.isEnabled())
                slider.setMixFromText (newValue);
        }

        juce::AccessibilityValueInterface::AccessibleValueRange getRange() const override
        {
            return { { 0.0, 1.0 }, 0.01 };
        }

    private:
        MixSlider& slider;
    };

    class MixAccessibilityHandler final : public juce::AccessibilityHandler
    {
    public:
        explicit MixAccessibilityHandler (MixSlider& sliderToWrap)
            : juce::AccessibilityHandler (sliderToWrap,
                                          juce::AccessibilityRole::slider,
                                          juce::AccessibilityActions{},
                                          juce::AccessibilityHandler::Interfaces { std::make_unique<MixValueInterface> (sliderToWrap) })
        {}
    };

    void adjustBy (float delta)
    {
        setFromNormalized (displayed + delta);
    }

    void setMixFromText (const juce::String& text)
    {
        const auto trimmed = text.trim();
        if (trimmed.isEmpty())
            return;
        // Accept the readable split ("A 43% / B 57%"), a single percentage or
        // a 0..1 fraction, so assistive clients can set a value as text.
        if (trimmed.containsIgnoreCase ("B"))
        {
            const auto afterB = trimmed.fromFirstOccurrenceOf ("B", false, true);
            setFromNormalized (static_cast<float> (afterB.retainCharacters ("0123456789.").getDoubleValue() / 100.0));
            return;
        }
        if (trimmed.contains ("%"))
        {
            setFromNormalized (static_cast<float> (trimmed.retainCharacters ("0123456789.-").getDoubleValue() / 100.0));
            return;
        }
        setFromNormalized (static_cast<float> (trimmed.getDoubleValue()));
    }

    void setFromX (float x)
    {
        const auto x0 = pad;
        const auto x1 = juce::jmax (x0 + 1.0f, static_cast<float> (getWidth()) - pad);
        setFromNormalized ((x - x0) / (x1 - x0));
    }

    void setFromNormalized (float value)
    {
        const auto next = clampEnsembleMix (value);
        if (std::abs (next - displayed) <= 0.0001f)
            return;
        displayed = next;
        if (onMixChanged)
            onMixChanged (displayed);
        repaint();
        if (auto* handler = getAccessibilityHandler())
            handler->notifyAccessibilityEvent (juce::AccessibilityEvent::valueChanged);
    }

    static constexpr float pad = 9.0f;
    float displayed = 0.5f;
};

std::unique_ptr<juce::AccessibilityHandler> MixSlider::createAccessibilityHandler()
{
    return std::make_unique<MixAccessibilityHandler> (*this);
}

/** Compact dropdown-style selector used by the Ensemble strip. */
class SelectorButton final : public juce::Button
{
public:
    SelectorButton() : juce::Button ("Choose ensemble model")
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        auto fill = hovered ? controlHover : controlFill;
        if (down)
            fill = fill.darker (0.10f);
        if (! isEnabled())
            fill = fill.withMultipliedAlpha (0.55f);
        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 3.5f);
        g.setColour (juce::Colour (0xff414952).withMultipliedAlpha (isEnabled() ? 1.0f : 0.55f));
        g.drawRoundedRectangle (bounds, 3.5f, 1.0f);
        g.setColour (textPrimary.withMultipliedAlpha (isEnabled() ? 0.95f : 0.42f));
        g.setFont (uiFont (11.0f, false));
        g.drawFittedText (getButtonText(), getLocalBounds().reduced (10, 0).withTrimmedRight (16),
                          juce::Justification::centredLeft, 1, 0.82f);

        const auto cx = static_cast<float> (getWidth()) - 14.0f;
        const auto cy = static_cast<float> (getHeight()) * 0.5f;
        juce::Path chevron;
        chevron.startNewSubPath (cx - 3.4f, cy - 1.6f);
        chevron.lineTo (cx, cy + 1.9f);
        chevron.lineTo (cx + 3.4f, cy - 1.6f);
        g.setColour ((hovered ? textPrimary : textSecondary).withMultipliedAlpha (isEnabled() ? 0.9f : 0.4f));
        g.strokePath (chevron, juce::PathStrokeType (1.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.45f));
            g.drawRoundedRectangle (bounds.reduced (2.0f), 2.5f, 1.0f);
        }
    }
};

constexpr int trackHeaderHeight = 45;
constexpr int trackRulerHeight = 22;
constexpr int ensembleBarHeight = 42;
// Wide enough for a caption column plus "A 43%  /  B 57%" or a loaded model name.
constexpr int ensembleReadoutWidth = 200;
constexpr int editorHeaderHeight = 46;
constexpr int trackLaneInset = 5;
constexpr int trackStripWidth = 156;
constexpr int trackFaderWidth = 26;
constexpr int trackLeftPad = 3;
constexpr int trackRightPad = 3;
constexpr int trackToggleSize = 25;
constexpr int trackToggleGap = 6;
constexpr int trackFaderDbGap = 4;
constexpr int trackDbWidth = 46;

/** Data and chrome painted by the unified track surface. The editor owns the
    polling and animation; rows and controls read from this live snapshot.
*/
struct TrackViewState
{
    juce::String title;
    juce::String detail;
    juce::String stateText;
    juce::Colour stateColour = textSecondary;
    juce::Colour liveAccent = coral;
    std::shared_ptr<const WaveformOverview> sourceOverview;
    std::shared_ptr<const WaveformOverview> partialOverview;
    std::shared_ptr<const WaveformOverview> finalOverview;
    double durationSeconds = 0.0;
    float reveal = 0.0f;
    bool liveView = false;
    bool finalView = false;
    bool sourceVisible = false;
    bool busy = false;
    bool araBound = false;
    bool standalone = false;
    bool clipValid = false;
    // Raw host-reported cursor, refreshed from Session at 30 Hz.
    float hostPlayheadFraction = -1.0f;
    bool hostPlayheadPlaying = false;
    // True while the host is still feeding transport callbacks, even when its
    // position lies outside the clip (hostPlayheadFraction == -1).
    bool hostCursorReported = false;
    // Bright moving/parked transport head reported by, or optimistically
    // following a seek to, the host.
    float playheadFraction = -1.0f;
    bool playheadPlaying = false;
    // Cool-blue play-position (edit/start) head, distinct from the playback
    // head above. It marks where playback starts or resumes.
    float playPositionFraction = -1.0f;
};

/** Gain, mute and solo for one stem lane. It sits inside that lane's bounds so
    every waveform row remains a complete channel strip.
*/
class TrackControls final : public juce::Component
{
public:
    TrackControls (int index,
                   const juce::String& trackLabel,
                   std::function<std::shared_ptr<Session>()> sessionGetter,
                   std::function<void()> stateChanged)
        : mixIndex (index), getSession (std::move (sessionGetter)),
          onStateChanged (std::move (stateChanged)),
          fader (trackLabel),
          muteButton ("M", juce::Colour (0xffd9a552)),
          soloButton ("S", juce::Colour (0xff6eaecb))
    {
        // The visible buttons stay compact "M"/"S"; their accessible names
        // carry the lane so repeated toggles are distinguishable.
        const auto name = trackLabel.isNotEmpty() ? trackLabel : juce::String ("Stem");
        muteButton.setTitle ("Mute " + name);
        muteButton.setDescription ("Mute the " + name + " stem");
        muteButton.setTooltip ("Mute " + name);
        soloButton.setTitle ("Solo " + name);
        soloButton.setDescription ("Solo the " + name + " stem");
        soloButton.setTooltip ("Solo " + name);
        fader.setAccent (coral);
        addAndMakeVisible (fader);
        addAndMakeVisible (muteButton);
        addAndMakeVisible (soloButton);
        fader.onGainDb = [this] (float db)
        {
            if (auto session = getSession())
                session->setGain (mixIndex, db <= -59.9f ? 0.0f : Session::decibelsToGain (db));
        };
        muteButton.onClick = [this]
        {
            if (auto session = getSession())
                session->setMuted (mixIndex, muteButton.getToggleState());
            if (onStateChanged)
                onStateChanged();
        };
        soloButton.onClick = [this]
        {
            if (auto session = getSession())
                session->setSoloed (mixIndex, soloButton.getToggleState());
            if (onStateChanged)
                onStateChanged();
        };
    }

    void refresh (bool rowDimmed, bool rowActive)
    {
        auto session = getSession();
        if (session == nullptr)
            return;

        const bool editable = rowActive && session->getRenderCache() != nullptr;
        if (fader.isEnabled() != editable)
        {
            fader.setEnabled (editable);
            muteButton.setEnabled (editable);
            soloButton.setEnabled (editable);
            repaint();
        }

        const auto gain = session->getGain (mixIndex);
        const auto muted = session->isMuted (mixIndex);
        const auto soloed = session->isSoloed (mixIndex);
        if (std::abs (gain - lastGain) > 0.00005f)
        {
            lastGain = gain;
            fader.setGainLinear (gain);
            repaint();
        }
        if (muted != lastMuted)
        {
            lastMuted = muted;
            muteButton.setToggleState (muted, juce::dontSendNotification);
            repaint();
        }
        if (soloed != lastSoloed)
        {
            lastSoloed = soloed;
            soloButton.setToggleState (soloed, juce::dontSendNotification);
            repaint();
        }
        if (dimmed != rowDimmed || active != editable)
        {
            dimmed = rowDimmed;
            active = editable;
            repaint();
        }
    }

    int faderCentreX() const noexcept { return fader.getX() + fader.getWidth() / 2; }
    int toggleCentreX() const noexcept { return (muteButton.getX() + soloButton.getRight()) / 2; }

    void resized() override
    {
        const auto h = getHeight();
        const auto w = getWidth();
        const auto soloX = w - trackRightPad - trackToggleSize;
        const auto muteX = soloX - trackToggleGap - trackToggleSize;
        fader.setBounds (trackLeftPad, 0, trackFaderWidth, h);
        muteButton.setBounds (muteX, (h - trackToggleSize) / 2, trackToggleSize, trackToggleSize);
        soloButton.setBounds (soloX, (h - trackToggleSize) / 2, trackToggleSize, trackToggleSize);
        dbX = trackLeftPad + trackFaderWidth + trackFaderDbGap;
    }

    void paint (juce::Graphics& g) override
    {
        if (! active)
        {
            g.setColour (textSecondary.withAlpha (0.42f));
            g.setFont (monoFont (10.4f));
            g.drawText ("--", dbX, 0, trackDbWidth, getHeight(), juce::Justification::centredRight, false);
            return;
        }

        juce::String dbText;
        if (lastGain <= 0.00005f)
            dbText = "-inf dB";
        else
        {
            const auto db = Session::gainToDecibels (lastGain);
            dbText = (db > 0.05f ? "+" : "") + juce::String (db, 1) + " dB";
        }
        const auto changed = std::abs (Session::gainToDecibels (juce::jmax (lastGain, 0.0001f))) > 0.1f;
        auto colour = changed ? textPrimary : textSecondary;
        g.setColour (colour.withMultipliedAlpha (dimmed ? 0.46f : 1.0f));
        g.setFont (monoFont (10.4f));
        g.drawText (dbText, dbX, 0, trackDbWidth, getHeight(), juce::Justification::centredRight, false);
    }

private:
    int mixIndex = -1;
    std::function<std::shared_ptr<Session>()> getSession;
    std::function<void()> onStateChanged;
    LevelFader fader;
    MiniToggleButton muteButton;
    MiniToggleButton soloButton;
    int dbX = 0;
    float lastGain = -99.0f;
    bool lastMuted = false;
    bool lastSoloed = false;
    bool dimmed = false;
    bool active = false;
};

/** A single audio-work surface: clip header and time ruler above one stack of
    track lanes. Each stem lane owns its waveform and its channel strip; the
    neutral source lane sits above them with the Original monitor control.
*/
class TrackPanel final : public juce::Component
{
public:
    using DragFileProvider = std::function<juce::File (const juce::String& stemId, juce::String& error)>;
    using NoticeCallback = std::function<void (const juce::String& message, bool isError)>;
    using SeekHandler = std::function<bool(float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback)>;

    TrackPanel (std::function<std::shared_ptr<Session>()> sessionGetter,
                DragFileProvider dragFileProvider,
                SeekHandler seekHandler,
                NoticeCallback noticeCallback)
        : getSession (std::move (sessionGetter)),
          getDragFile (std::move (dragFileProvider)),
          onSeek (std::move (seekHandler)),
          onNotice (std::move (noticeCallback)),
          originalButton ("Original", PillButton::Style::Secondary)
    {
        addAndMakeVisible (originalButton);
        originalButton.setToggleable (true);
        originalButton.setDescription ("Monitor the original clip instead of the separated stems");
        originalButton.setTooltip ("Play the original clip instead of the separated stems");
        originalButton.onClick = [this]
        {
            if (auto session = getSession())
            {
                if (session->getRenderCache() == nullptr)
                    return;
                session->setListeningToOriginal (! session->isListeningToOriginal());
            }
            refresh();
            repaint();
        };
    }

    void refresh()
    {
        auto session = getSession();
        if (session == nullptr)
            return;

        const auto cache = session->getRenderCache();
        const auto status = session->getStatus();
        const auto clipInfo = session->getClipInfo();
        const bool playbackSupported = ! clipInfo.timeStretched;
        reconcileRows (cache, status, session->getSelectedModelId(),
                       session->isEnsembleSelected(), session->getEnsembleSettings());

        const bool original = cache != nullptr && session->isListeningToOriginal();
        const bool anySolo = cache != nullptr && session->hasAnySolo (*cache);
        for (auto& row : rows)
        {
            if (! row.isSource && row.hasAudio)
            {
                row.muted = session->isMuted (row.mixIndex);
                row.soloed = session->isSoloed (row.mixIndex);
                row.dimmed = original || row.muted || (anySolo && ! row.soloed);
            }
            else
            {
                row.muted = row.soloed = row.dimmed = false;
            }

            if (row.controls != nullptr)
                row.controls->refresh (row.dimmed, row.hasAudio);
            row.draggable = ! row.isSource && row.hasAudio && cache != nullptr && ! status.isBusy()
                            && playbackSupported;
        }

        const auto rowIsDraggable = [this] (int index)
        {
            return juce::isPositiveAndBelow (index, static_cast<int> (rows.size()))
                   && rows[static_cast<size_t> (index)].draggable;
        };
        if (hoveredDragRow >= 0 && ! rowIsDraggable (hoveredDragRow))
        {
            hoveredDragRow = -1;
            setMouseCursor (juce::MouseCursor::NormalCursor);
        }
        if (pendingDragRow >= 0 && ! rowIsDraggable (pendingDragRow))
            pendingDragRow = -1;

        originalButton.setEnabled (cache != nullptr && playbackSupported);
        originalButton.setHighlighted (original);
        originalButton.setToggleState (original, juce::dontSendNotification);
        originalButton.setVisible (true);

        const auto nowMs = juce::Time::getMillisecondCounterHiRes();
        servicePendingSeek (nowMs);
        resolveDisplayedPlayhead (nowMs);
    }

    void resized() override
    {
        layoutRows();
    }

    void mouseMove (const juce::MouseEvent& event) override
    {
        if (scrubbing)
            return;
        float seekFraction = 0.0f;
        if (seekFractionAt (event.position, seekFraction))
        {
            if (hoveredDragRow >= 0)
            {
                hoveredDragRow = -1;
                repaint();
            }
            setMouseCursor (juce::MouseCursor::LeftRightResizeCursor);
            return;
        }
        const auto index = rowIndexAt (event.position);
        const auto hovered = index >= 0 && rows[static_cast<size_t> (index)].draggable ? index : -1;
        if (hovered != hoveredDragRow)
        {
            hoveredDragRow = hovered;
            repaint();
        }
        setMouseCursor (hovered >= 0 ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
    }

    void mouseExit (const juce::MouseEvent&) override
    {
        if (scrubbing)
            return;
        if (hoveredDragRow >= 0)
        {
            hoveredDragRow = -1;
            repaint();
        }
        setMouseCursor (juce::MouseCursor::NormalCursor);
    }

    void mouseDown (const juce::MouseEvent& event) override
    {
        pendingDragRow = -1;
        if (! event.mods.isLeftButtonDown())
            return;
        if (beginScrub (event.position))
            return;
        const auto index = rowIndexAt (event.position);
        if (index >= 0 && rows[static_cast<size_t> (index)].draggable)
            pendingDragRow = index;
    }

    void mouseDrag (const juce::MouseEvent& event) override
    {
        if (scrubbing)
        {
            continueScrub (event.position.x, juce::Time::getMillisecondCounterHiRes(), false);
            return;
        }
        if (pendingDragRow < 0)
            return;
        const auto index = pendingDragRow;
        pendingDragRow = -1;
        if (! juce::isPositiveAndBelow (index, static_cast<int> (rows.size())))
            return;
        const auto stemId = rows[static_cast<size_t> (index)].id;
        if (! rows[static_cast<size_t> (index)].draggable || getDragFile == nullptr)
            return;

        juce::String error;
        const auto file = getDragFile (stemId, error);
        if (! file.existsAsFile())
        {
            if (onNotice != nullptr)
                onNotice (error.isNotEmpty() ? error : juce::String ("Could not prepare that stem for dragging."), true);
            return;
        }

        juce::StringArray files;
        files.add (file.getFullPathName());
        if (! juce::DragAndDropContainer::performExternalDragDropOfFiles (files, true, this))
        {
            if (onNotice != nullptr)
                onNotice ("Could not start the drag. Try again from the track label.", true);
        }
        repaint();
    }

    void mouseUp (const juce::MouseEvent& event) override
    {
        if (scrubbing)
        {
            continueScrub (event.position.x, juce::Time::getMillisecondCounterHiRes(), true);
            scrubbing = false;
            setMouseCursor (juce::MouseCursor::LeftRightResizeCursor);
            return;
        }
        pendingDragRow = -1;
    }

    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        drawPanel (g, bounds, panel, 5.0f, border);

        drawHeader (g, bounds);
        drawRuler (g, bounds);
        for (size_t i = 0; i < rows.size(); ++i)
            drawTrack (g, rows[i], static_cast<int> (i));
        drawScanHead (g);
        drawPlayPositionHead (g);
        drawPlayhead (g);
        drawEmptyState (g);
    }

    TrackViewState view;

private:
    struct Row
    {
        juce::String id;
        juce::String label;
        int mixIndex = -1;
        bool isSource = false;
        bool hasAudio = false;
        bool muted = false;
        bool soloed = false;
        bool dimmed = false;
        bool draggable = false;
        juce::Rectangle<int> bounds;
        juce::Rectangle<int> plot;
        std::unique_ptr<TrackControls> controls;
    };

    struct RowSpec
    {
        juce::String id;
        juce::String label;
        int mixIndex = -1;
        bool isSource = false;
        bool hasAudio = false;
    };

    void reconcileRows (const std::shared_ptr<const RenderCache>& cache,
                        const JobStatus& status,
                        const juce::String& selectedModelId,
                        bool ensembleSelected,
                        const EnsembleSettings& ensembleSettings)
    {
        std::vector<RowSpec> specs;
        specs.push_back ({ "mix", "SOURCE", -1, true, cache != nullptr });

        if (cache != nullptr)
        {
            std::vector<const StemBuffer*> ordered;
            for (const auto& stem : cache->stems)
                ordered.push_back (&stem);
            std::sort (ordered.begin(), ordered.end(), [] (const StemBuffer* a, const StemBuffer* b)
            {
                return a->mixIndex < b->mixIndex;
            });
            for (const auto* stem : ordered)
                specs.push_back ({ stem->id,
                                   stem->label.isNotEmpty() ? stem->label : displayStemName (stem->id),
                                   stem->mixIndex, false, true });
        }
        else
        {
            const bool showEnsemble = status.ensemble || ensembleSelected;
            const auto plannedId = showEnsemble ? ensembleSettings.modelAId
                                                : (status.isBusy() && status.modelId.isNotEmpty() ? status.modelId : selectedModelId);
            if (const auto* model = ModelCatalog::find (plannedId))
            {
                for (const auto& id : model->stemIds)
                {
                    const auto mixIndex = canonicalStemIndex (id);
                    if (mixIndex >= 0)
                        specs.push_back ({ id, displayStemName (id), mixIndex, false, false });
                }
            }
        }

        bool unchanged = specs.size() == rows.size();
        for (size_t i = 0; unchanged && i < specs.size(); ++i)
        {
            const auto& spec = specs[i];
            const auto& row = rows[i];
            unchanged = spec.id == row.id && spec.label == row.label && spec.mixIndex == row.mixIndex
                        && spec.isSource == row.isSource && spec.hasAudio == row.hasAudio;
        }
        if (unchanged)
            return;

        hoveredDragRow = -1;
        pendingDragRow = -1;
        setMouseCursor (juce::MouseCursor::NormalCursor);
        rows.clear();
        for (const auto& spec : specs)
        {
            Row row;
            row.id = spec.id;
            row.label = spec.label;
            row.mixIndex = spec.mixIndex;
            row.isSource = spec.isSource;
            row.hasAudio = spec.hasAudio;
            if (! row.isSource)
            {
                row.controls = std::make_unique<TrackControls> (row.mixIndex, row.label, getSession, [this]
                {
                    refresh();
                    repaint();
                });
                addAndMakeVisible (*row.controls);
            }
            rows.push_back (std::move (row));
        }
        layoutRows();
        repaint();
    }

    void layoutRows()
    {
        const int w = getWidth();
        const int h = getHeight();
        if (rows.empty() || w <= 0 || h <= 0)
            return;

        gutter = juce::jlimit (98, 132, juce::roundToInt (static_cast<float> (w) * 0.116f));
        rowLeft = trackLaneInset;
        rowRight = w - trackLaneInset;
        dividerX = rowRight - trackStripWidth;
        stripX = dividerX + 8;
        plotLeft = rowLeft + gutter;
        plotWidth = juce::jmax (40, dividerX - 14 - plotLeft);

        const int gap = h < 600 ? 4 : 5;
        const int top = trackHeaderHeight + trackRulerHeight;
        const int bottomPad = 8;
        const int count = static_cast<int> (rows.size());
        const int usable = juce::jmax (count * 40, h - top - bottomPad - (count - 1) * gap);
        float totalWeight = 0.0f;
        for (const auto& row : rows)
            totalWeight += row.isSource ? 0.8f : 1.0f;

        int y = top;
        int consumed = 0;
        for (int i = 0; i < count; ++i)
        {
            auto& row = rows[static_cast<size_t> (i)];
            const int height = i == count - 1
                ? usable - consumed
                : juce::roundToInt (static_cast<float> (usable) * (row.isSource ? 0.8f : 1.0f) / totalWeight);
            consumed += height;
            row.bounds = { rowLeft, y, rowRight - rowLeft, height };
            const int verticalPad = height >= 80 ? 10 : 6;
            row.plot = { plotLeft, y + verticalPad, plotWidth, juce::jmax (8, height - 2 * verticalPad) };
            if (row.controls != nullptr)
                row.controls->setBounds (stripX, y, rowRight - stripX, height);
            y += height + gap;
        }

        const auto& source = rows.front();
        originalButton.setBounds (dividerX + (trackStripWidth - 100) / 2,
                                  source.bounds.getCentreY() - 13, 100, 26);
    }

    void drawHeader (juce::Graphics& g, juce::Rectangle<float> bounds)
    {
        const auto stateWidth = static_cast<float> (view.stateText.length()) * 5.8f + 17.0f;
        const auto stateX = bounds.getRight() - 16.0f - stateWidth;

        g.setColour (view.stateColour);
        g.fillEllipse (stateX, bounds.getY() + 15.0f, 5.0f, 5.0f);
        g.setColour (view.stateColour);
        g.setFont (uiFont (10.0f, false));
        g.drawFittedText (view.stateText, static_cast<int> (stateX) + 12, static_cast<int> (bounds.getY()) + 8,
                          static_cast<int> (stateWidth) - 10, 19, juce::Justification::centredRight, 1, 0.86f);

        const int x = static_cast<int> (bounds.getX()) + 15;
        const int y = static_cast<int> (bounds.getY());
        g.setColour (textPrimary);
        g.setFont (uiFont (13.8f, true));
        g.drawFittedText (view.title, x, y + 5, juce::jmax (120, static_cast<int> (stateX) - x - 14), 20,
                          juce::Justification::centredLeft, 1, 0.82f);
        g.setColour (textSecondary.withAlpha (0.90f));
        g.setFont (uiFont (9.8f, false));
        g.drawFittedText (view.detail, x, y + 23, juce::jmax (180, static_cast<int> (bounds.getWidth()) - 30), 14,
                          juce::Justification::centredLeft, 1, 0.86f);
        g.setColour (borderSoft);
        g.fillRect (1.0f, static_cast<float> (trackHeaderHeight - 1), bounds.getWidth() - 2.0f, 1.0f);
    }

    void drawRuler (juce::Graphics& g, juce::Rectangle<float>)
    {
        const int rulerY = trackHeaderHeight;
        g.setFont (uiFont (8.4f, true));
        g.setColour (textSecondary.withAlpha (0.62f));
        g.drawText ("TRACK", rowLeft + 16, rulerY, 80, trackRulerHeight, juce::Justification::centredLeft, false);

        const int monoY = rulerY + 3;
        const auto duration = view.durationSeconds;
        if (duration > 0.0)
        {
            const std::array<double, 13> steps { 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0 };
            double step = steps.back();
            for (const auto candidate : steps)
            {
                if (duration / candidate <= 8.0)
                {
                    step = candidate;
                    break;
                }
            }
            if (duration / step > 8.0)
                step = duration / 8.0;

            g.setFont (monoFont (8.2f));
            for (double t = 0.0; t <= duration + step * 0.001; t += step)
            {
                const auto fraction = static_cast<float> (t / duration);
                const auto x = static_cast<float> (plotLeft) + fraction * static_cast<float> (plotWidth);
                g.setColour (juce::Colour (0xffdbe2eb).withAlpha (0.16f));
                g.fillRect (x, static_cast<float> (rulerY + trackRulerHeight - 4), 1.0f, 3.0f);
                g.setColour (textSecondary.withAlpha (0.74f));
                const auto label = rulerLabel (t, duration, step);
                constexpr float labelWidth = 42.0f;
                const auto labelX = fraction < 0.015f ? x : (fraction > 0.985f ? x - labelWidth : x - labelWidth * 0.5f);
                g.drawText (label, static_cast<int> (labelX), monoY, static_cast<int> (labelWidth), 13,
                            fraction < 0.015f ? juce::Justification::centredLeft
                                              : (fraction > 0.985f ? juce::Justification::centredRight : juce::Justification::centred),
                            false);
            }
        }

        g.setFont (uiFont (8.4f, true));
        g.setColour (textSecondary.withAlpha (0.55f));
        for (const auto& row : rows)
        {
            if (row.controls != nullptr)
            {
                const int faderX = row.controls->getX() + row.controls->faderCentreX();
                const int toggleX = row.controls->getX() + row.controls->toggleCentreX();
                g.drawText ("LEVEL", faderX - 36, rulerY, 72, trackRulerHeight, juce::Justification::centred, false);
                g.drawText ("M / S", toggleX - 30, rulerY, 60, trackRulerHeight, juce::Justification::centred, false);
                break;
            }
        }
    }

    void drawTrack (juce::Graphics& g, const Row& row, int index)
    {
        const auto lane = row.bounds.toFloat();
        const auto colour = waveformColour (row.id);
        const bool livePrediction = view.liveView && ! row.isSource && ! row.hasAudio;
        const bool placeholder = ! row.hasAudio && ! livePrediction && ! row.isSource;
        const float labelAlpha = row.isSource ? 0.95f
                                : (placeholder ? 0.50f : (row.dimmed ? 0.46f : 0.95f));
        const float accentAlpha = row.isSource ? 0.86f
                                 : (placeholder ? 0.48f : (row.dimmed ? 0.42f : 0.96f));

        g.setColour (index % 2 == 0 ? juce::Colour (0xff202429) : juce::Colour (0xff1d2126));
        g.fillRoundedRectangle (lane, 3.0f);
        g.setColour (colour.withAlpha (accentAlpha));
        g.fillRect (lane.getX(), lane.getY() + 1.0f, 3.0f, lane.getHeight() - 2.0f);

        if (row.isSource)
        {
            g.setColour (textSecondary.withMultipliedAlpha (labelAlpha));
            g.setFont (uiFont (12.4f, true));
            const auto centreY = static_cast<int> (lane.getCentreY());
            g.drawFittedText (row.label.toUpperCase(),
                              rowLeft + 17, centreY - 19, gutter - 22, 20,
                              juce::Justification::centredLeft, 1, 0.82f);
            g.setColour (textSecondary.withAlpha (0.58f * labelAlpha));
            g.setFont (uiFont (8.0f, true));
            g.drawFittedText ("REFERENCE MIX", rowLeft + 17, centreY + 2, gutter - 22, 14,
                              juce::Justification::centredLeft, 1, 0.82f);
        }
        else
        {
            g.setColour (colour.interpolatedWith (textPrimary, 0.12f).withAlpha (labelAlpha));
            g.setFont (uiFont (12.4f, true));
            g.drawFittedText (row.label.toUpperCase(), rowLeft + 17, row.bounds.getY(),
                              gutter - (row.draggable ? 42 : 22), row.bounds.getHeight(),
                              juce::Justification::centredLeft, 1, 0.80f);

            if (row.draggable)
            {
                const bool hovered = index == hoveredDragRow;
                const float handleCentreX = static_cast<float> (rowLeft + gutter - 16);
                const float handleCentreY = lane.getCentreY();
                if (hovered)
                {
                    g.setColour (controlHover.withAlpha (0.94f));
                    g.fillRoundedRectangle (handleCentreX - 8.0f, handleCentreY - 11.0f, 16.0f, 22.0f, 3.0f);
                }
                g.setColour ((hovered ? textPrimary : textSecondary).withAlpha (hovered ? 0.95f
                                                                                         : (row.dimmed ? 0.34f : 0.55f)));
                for (int column = 0; column < 2; ++column)
                    for (int plug = 0; plug < 3; ++plug)
                        g.fillEllipse (handleCentreX - 3.2f + static_cast<float> (column) * 4.2f,
                                       handleCentreY - 5.5f + static_cast<float> (plug) * 4.4f, 2.2f, 2.2f);
            }
        }

        if (row.plot.getWidth() < 12 || row.plot.getHeight() < 6)
            return;

        const auto plot = row.plot.toFloat();
        g.setColour (editorBed);
        g.fillRoundedRectangle (plot, 2.5f);

        // The taller lane carries real amplitude shape; faint guides make the
        // extra vertical resolution readable without competing with the signal.
        const auto centreY = plot.getCentreY();
        const auto halfHeight = plot.getHeight() * 0.5f;
        g.setColour (juce::Colour (0xffffffff).withAlpha (0.030f));
        g.fillRect (plot.getX() + 1.0f, std::floor (centreY - halfHeight * 0.5f), plot.getWidth() - 2.0f, 1.0f);
        g.fillRect (plot.getX() + 1.0f, std::floor (centreY + halfHeight * 0.5f), plot.getWidth() - 2.0f, 1.0f);

        if (view.durationSeconds > 0.0)
        {
            const auto ticks = rulerTicks (view.durationSeconds);
            g.setColour (juce::Colour (0xffffffff).withAlpha (0.032f));
            for (const auto& tick : ticks)
            {
                const auto x = plot.getX() + tick.fraction * plot.getWidth();
                g.fillRect (x, plot.getY() + 1.0f, 1.0f, plot.getHeight() - 2.0f);
            }
        }

        g.setColour (colour.withAlpha (row.dimmed ? 0.075f : 0.18f));
        g.fillRect (plot.getX(), std::floor (centreY), plot.getWidth(), 1.0f);

        const bool isMix = row.isSource;
        const WaveformLane* actual = nullptr;
        const WaveformLane* ghost = nullptr;
        if (view.finalView && view.finalOverview != nullptr)
            actual = view.finalOverview->findLane (row.id);
        else if (isMix)
        {
            if (view.sourceVisible && view.sourceOverview != nullptr)
                actual = view.sourceOverview->findLane ("mix");
        }
        else if (view.liveView)
        {
            actual = view.partialOverview != nullptr ? view.partialOverview->findLane (row.id) : nullptr;
            ghost = view.sourceOverview != nullptr ? view.sourceOverview->findLane ("mix") : nullptr;
        }

        if (view.liveView && ghost != nullptr && ! isMix && view.reveal > 0.001f)
        {
            const auto ghostBinCount = laneBins (*ghost);
            const auto ghostBins = juce::jlimit (0, ghostBinCount, static_cast<int> (std::ceil (view.reveal * static_cast<float> (ghostBinCount))));
            const auto ghostPath = envelopePath (*ghost, ghostBins, plot);
            if (! ghostPath.isEmpty())
            {
                g.setColour (colour.withAlpha (0.255f));
                g.fillPath (ghostPath);
            }
        }
        if (actual != nullptr)
        {
            const auto actualBinCount = laneBins (*actual);
            auto validBins = actualBinCount;
            if (view.liveView && ! isMix && view.partialOverview != nullptr)
                validBins = juce::jlimit (0, actualBinCount, static_cast<int> (std::ceil (view.partialOverview->coveredFraction * static_cast<float> (actualBinCount))));
            const auto waveform = envelopePath (*actual, validBins, plot);
            if (! waveform.isEmpty())
            {
                const auto alpha = isMix ? 0.70f : (row.dimmed ? 0.33f : 0.94f);
                g.setColour (colour.withAlpha (alpha));
                g.fillPath (waveform);
            }
        }

        if (view.liveView && view.sourceOverview != nullptr && view.reveal > 0.002f && view.reveal < 0.998f)
        {
            const auto frontX = plot.getX() + juce::jlimit (0.0f, 1.0f, view.reveal) * plot.getWidth();
            const auto sweepStart = juce::jmax (plot.getX(), frontX - 34.0f);
            if (frontX > sweepStart)
            {
                g.setGradientFill (juce::ColourGradient (view.liveAccent.withAlpha (0.0f), sweepStart, 0.0f,
                                                         view.liveAccent.withAlpha (0.13f), frontX, 0.0f, false));
                g.fillRect (sweepStart, plot.getY(), frontX - sweepStart, plot.getHeight());
            }
            const auto fadeEnd = juce::jmin (plot.getRight(), frontX + 24.0f);
            if (fadeEnd > frontX)
            {
                g.setGradientFill (juce::ColourGradient (view.liveAccent.withAlpha (0.105f), frontX, 0.0f,
                                                         view.liveAccent.withAlpha (0.0f), fadeEnd, 0.0f, false));
                g.fillRect (frontX, plot.getY(), fadeEnd - frontX, plot.getHeight());
            }
            g.setColour (juce::Colour (0xffdceffb).withAlpha (0.90f));
            g.fillRect (frontX - 0.75f, plot.getY(), 1.5f, plot.getHeight());
        }

        g.setColour (juce::Colour (0xff2b323a));
        g.drawRoundedRectangle (plot.reduced (0.5f), 2.5f, 1.0f);
        g.setColour (borderSoft.withAlpha (0.65f));
        g.fillRect (static_cast<float> (dividerX), lane.getY() + 13.0f, 1.0f, juce::jmax (0.0f, lane.getHeight() - 26.0f));
    }

    void drawScanHead (juce::Graphics& g)
    {
        if (! view.liveView || view.sourceOverview == nullptr || rows.empty()
            || view.reveal <= 0.002f || view.reveal >= 0.998f)
            return;
        const auto plot = rows.front().plot.toFloat();
        const auto frontX = plot.getX() + juce::jlimit (0.0f, 1.0f, view.reveal) * plot.getWidth();
        g.setColour (view.liveAccent);
        g.fillEllipse (frontX - 2.2f, plot.getY() - 2.2f, 4.4f, 4.4f);
    }

    /** The play-position head: a cool-blue pentagon cap and line marking the
        cursor where playback starts or resumes. It stays parked here while
        the separate white playback head travels ahead during transport, and
        follows clicks/drags made in the plug-in ruler or source lane.
    */
    void drawPlayPositionHead (juce::Graphics& g)
    {
        if (view.playPositionFraction < 0.0f || view.durationSeconds <= 0.0 || rows.empty() || plotWidth < 12)
            return;
        const auto x = xForFraction (view.playPositionFraction);
        const auto rulerY = static_cast<float> (trackHeaderHeight);
        const auto top = rulerY + 7.0f;
        const auto bottom = rows.back().bounds.toFloat().getBottom() - 1.0f;
        if (bottom <= top)
            return;

        const auto accent = coral.brighter (0.22f);
        const auto alpha = scrubbing ? 0.98f : (view.playheadPlaying ? 0.90f : 0.92f);
        // Slightly wider than the white playback head so both remain visible
        // when they coincide at a pinned border or at the start of playback.
        g.setColour (juce::Colour (0xff0c0f12).withAlpha (0.46f));
        g.fillRect (x - 2.25f, top, 4.5f, bottom - top);
        g.setColour (accent.withAlpha (0.10f));
        g.fillRect (x - 3.25f, top, 6.5f, bottom - top);
        g.setColour (accent.withAlpha (alpha));
        g.fillRect (x - 1.25f, top, 2.5f, bottom - top);

        juce::Path cap;
        cap.startNewSubPath (x - 5.6f, rulerY + 2.6f);
        cap.lineTo (x + 5.6f, rulerY + 2.6f);
        cap.lineTo (x + 5.6f, rulerY + 6.8f);
        cap.lineTo (x, rulerY + 13.0f);
        cap.lineTo (x - 5.6f, rulerY + 6.8f);
        cap.closeSubPath();
        g.setColour (accent.withAlpha (alpha));
        g.fillPath (cap);
    }

    /** The playback head: a near-white triangle cap and line at the host's
        moving transport position. It is bright while rolling and dimmer if a
        host reports a stationary playback cursor distinct from play position.
    */
    void drawPlayhead (juce::Graphics& g)
    {
        if (view.playheadFraction < 0.0f || view.durationSeconds <= 0.0 || rows.empty() || plotWidth < 12)
            return;
        const bool coincides = view.playPositionFraction >= 0.0f
                               && std::abs (view.playheadFraction - view.playPositionFraction) < 0.0005f;
        if (! view.playheadPlaying && coincides)
            return;

        const auto plot = rows.front().plot.toFloat();
        const auto x = plot.getX() + juce::jlimit (0.0f, 1.0f, view.playheadFraction) * plot.getWidth();
        const auto rulerY = static_cast<float> (trackHeaderHeight);
        const auto top = rulerY + 7.0f;
        const auto bottom = rows.back().bounds.toFloat().getBottom() - 1.0f;
        if (bottom <= top)
            return;

        const auto headColour = juce::Colour (0xfff0f5fa);
        const auto alpha = view.playheadPlaying ? 0.97f : 0.60f;
        // A dark guard and a soft halo keep the thin line legible over both
        // the dark editor bed and the brightest waveform peaks.
        // When coincident, the blue head underneath already supplies both;
        // leave its wider rim visible around the white head instead of hiding
        // it with this guard.
        if (! coincides)
        {
            g.setColour (juce::Colour (0xff0c0f12).withAlpha (view.playheadPlaying ? 0.52f : 0.32f));
            g.fillRect (x - 1.5f, top, 3.0f, bottom - top);
        }
        if (view.playheadPlaying && ! coincides)
        {
            g.setColour (headColour.withAlpha (0.11f));
            g.fillRect (x - 2.5f, top, 5.0f, bottom - top);
        }
        g.setColour (headColour.withAlpha (alpha));
        g.fillRect (x - 0.75f, top, 1.5f, bottom - top);

        juce::Path cap;
        cap.startNewSubPath (x - 4.5f, rulerY + 3.0f);
        cap.lineTo (x + 4.5f, rulerY + 3.0f);
        cap.lineTo (x, rulerY + 11.0f);
        cap.closeSubPath();
        g.setColour (headColour.withAlpha (alpha));
        g.fillPath (cap);
    }

    void drawEmptyState (juce::Graphics& g)
    {
        const bool hasAnyData = (view.finalView && view.finalOverview != nullptr)
                                || (view.sourceVisible && view.sourceOverview != nullptr);
        if (hasAnyData || rows.empty())
            return;

        const bool waitingForSource = view.araBound && view.clipValid && ! view.busy;
        const auto centreX = static_cast<float> (plotLeft) + static_cast<float> (plotWidth) * 0.5f;
        const auto centreY = static_cast<float> (trackHeaderHeight + trackRulerHeight)
                             + static_cast<float> (getHeight() - trackHeaderHeight - trackRulerHeight - 8) * 0.5f;
        g.setColour (textPrimary.withAlpha (0.82f));
        g.setFont (uiFont (12.6f, false));
        g.drawText (view.busy ? "Preparing waveform preview"
                              : (waitingForSource ? "Reading original waveform" : "Waveform"),
                    static_cast<int> (centreX) - 220, static_cast<int> (centreY) - 20, 440, 20,
                    juce::Justification::centred, false);
        g.setColour (textSecondary.withAlpha (0.68f));
        g.setFont (uiFont (10.2f, false));
        const auto subtitle = view.busy ? juce::String ("Waiting for the first Metal chunks")
                                        : (waitingForSource ? juce::String ("The source lane appears as soon as the audio clip has been read")
                                                            : (! view.araBound ? juce::String ("Open or drop an audio file to begin")
                                                                               : (view.clipValid ? juce::String ("Separate the clip to see each stem waveform")
                                                                                                 : (view.standalone ? juce::String ("Open or drop an audio file to begin")
                                                                                                                    : juce::String ("Waiting for the ARA host to provide an audio clip")))));
        g.drawFittedText (subtitle, static_cast<int> (centreX) - 230, static_cast<int> (centreY) + 2, 460, 18,
                          juce::Justification::centred, 1, 0.82f);
    }

    int rowIndexAt (juce::Point<float> position) const noexcept
    {
        if (position.x < static_cast<float> (rowLeft) || position.x >= static_cast<float> (dividerX))
            return -1;
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].bounds.toFloat().contains (position))
                return static_cast<int> (i);
        return -1;
    }

    static int laneBins (const WaveformLane& lane) noexcept
    {
        return static_cast<int> (juce::jmin (lane.minima.size(), lane.maxima.size()));
    }

    static juce::Path envelopePath (const WaveformLane& lane, int validBins, juce::Rectangle<float> plot)
    {
        juce::Path path;
        const auto bins = laneBins (lane);
        if (bins <= 0 || validBins <= 0 || plot.getWidth() <= 1.0f)
            return path;
        validBins = juce::jlimit (1, bins, validBins);
        const auto centreY = plot.getCentreY();
        const auto amplitude = plot.getHeight() * 0.5f;
        const auto xFor = [&] (int bin)
        {
            return plot.getX() + (bins > 1 ? static_cast<float> (bin) / static_cast<float> (bins - 1) : 0.0f) * plot.getWidth();
        };

        path.startNewSubPath (xFor (0), centreY - lane.maxima[0] * amplitude);
        for (int bin = 1; bin < validBins; ++bin)
            path.lineTo (xFor (bin), centreY - lane.maxima[static_cast<size_t> (bin)] * amplitude);
        for (int bin = validBins - 1; bin >= 0; --bin)
            path.lineTo (xFor (bin), centreY - lane.minima[static_cast<size_t> (bin)] * amplitude);
        path.closeSubPath();
        return path;
    }

    struct RulerTick
    {
        float fraction = 0.0f;
        juce::String label;
    };

    static double rulerStep (double duration)
    {
        const std::array<double, 13> steps { 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0 };
        double step = steps.back();
        for (const auto candidate : steps)
        {
            if (duration / candidate <= 8.0)
            {
                step = candidate;
                break;
            }
        }
        if (duration / step > 8.0)
            step = duration / 8.0;
        return step;
    }

    static std::vector<RulerTick> rulerTicks (double duration)
    {
        std::vector<RulerTick> ticks;
        if (duration <= 0.0)
            return ticks;
        const auto step = rulerStep (duration);
        for (double t = 0.0; t <= duration + step * 0.001; t += step)
            ticks.push_back ({ static_cast<float> (t / duration), rulerLabel (t, duration, step) });
        return ticks;
    }

    float fractionAtX (float x) const noexcept
    {
        if (plotWidth <= 0)
            return 0.0f;
        return juce::jlimit (0.0f, 1.0f, (x - static_cast<float> (plotLeft)) / static_cast<float> (plotWidth));
    }

    float xForFraction (float fraction) const noexcept
    {
        return static_cast<float> (plotLeft) + juce::jlimit (0.0f, 1.0f, fraction) * static_cast<float> (plotWidth);
    }

    /** Returns the fraction of a visible playback/play-position head within
        grabbing distance of x, or -1 when neither line is under the pointer.
    */
    float headFractionNearX (float x) const noexcept
    {
        if (view.playheadFraction >= 0.0f
            && std::abs (x - xForFraction (view.playheadFraction)) <= 6.0f)
            return view.playheadFraction;
        if (view.playPositionFraction >= 0.0f
            && std::abs (x - xForFraction (view.playPositionFraction)) <= 6.0f)
            return view.playPositionFraction;
        return -1.0f;
    }

    /** Returns the clip fraction under a pointer that should start or continue
        a seek. Ready stem rows keep their drag-to-DAW gesture: there the ruler,
        SOURCE/placeholder lanes and the visible playhead line are the handles.
    */
    bool seekFractionAt (juce::Point<float> position, float& fraction) const noexcept
    {
        if (plotWidth < 12 || rows.empty() || view.durationSeconds <= 0.0)
            return false;
        const auto x = position.x;
        const auto y = position.y;
        if (x < static_cast<float> (plotLeft) - 3.0f || x > static_cast<float> (plotLeft + plotWidth) + 3.0f)
            return false;
        const auto rulerTop = static_cast<float> (trackHeaderHeight);
        const auto rulerBottom = rulerTop + static_cast<float> (trackRulerHeight);
        if (y >= rulerTop && y < rulerBottom)
        {
            fraction = fractionAtX (x);
            return true;
        }
        if (y < rulerBottom || y > rows.back().bounds.toFloat().getBottom())
            return false;
        // Grabbing the visible line works over any lane, including completed
        // stems whose waveform otherwise starts an external file drag.
        if (headFractionNearX (x) >= 0.0f)
        {
            fraction = fractionAtX (x);
            return true;
        }
        for (const auto& row : rows)
        {
            if (y < static_cast<float> (row.bounds.getY()) || y >= static_cast<float> (row.bounds.getBottom()))
                continue;
            const auto plot = row.plot.toFloat().expanded (2.0f, 0.0f);
            if (! row.draggable && plot.getX() <= x && x <= plot.getRight())
            {
                fraction = fractionAtX (x);
                return true;
            }
            break;
        }
        return false;
    }

    bool beginScrub (juce::Point<float> position)
    {
        float requested = 0.0f;
        if (! seekFractionAt (position, requested))
            return false;
        // Grabbing an existing head from a lane keeps its exact position and
        // preserves the pointer-to-line offset for the whole drag. Clicks on
        // the ruler or open lane seek directly to the pointer.
        auto grabOffset = 0.0f;
        const auto rulerBottom = static_cast<float> (trackHeaderHeight + trackRulerHeight);
        if (position.y >= rulerBottom)
        {
            if (const auto hit = headFractionNearX (position.x); hit >= 0.0f)
                grabOffset = hit - fractionAtX (position.x);
        }
        float applied = requested;
        if (std::abs (grabOffset) > 1.0e-7f)
            applied = juce::jlimit (0.0f, 1.0f, requested + grabOffset);
        const auto mappedRequest = applied;
        const bool wasPlaying = view.hostPlayheadPlaying;
        if (onSeek == nullptr || ! onSeek (mappedRequest, applied, true, wasPlaying))
            return false;
        const auto nowMs = juce::Time::getMillisecondCounterHiRes();
        scrubbing = true;
        resumeTransportAfterScrub = wasPlaying;
        scrubGrabOffset = grabOffset;
        seekPreviewFraction = applied;
        playAnchor.noteSeekAnchor (applied);
        localPlaybackPending = wasPlaying;
        lastSeekSentMs = nowMs;
        seekRequestPending = false;
        pendingDragRow = -1;
        hoveredDragRow = -1;
        resolveDisplayedPlayhead (nowMs);
        setMouseCursor (juce::MouseCursor::LeftRightResizeCursor);
        repaint();
        return true;
    }

    void continueScrub (float x, double nowMs, bool forceSend)
    {
        const auto requested = juce::jlimit (0.0f, 1.0f, fractionAtX (x) + scrubGrabOffset);
        const bool sendNow = forceSend || nowMs - lastSeekSentMs >= 30.0;
        float applied = requested;
        if (onSeek != nullptr && onSeek (requested, applied, sendNow, resumeTransportAfterScrub))
        {
            seekPreviewFraction = applied;
            playAnchor.noteSeekAnchor (applied);
            if (resumeTransportAfterScrub)
                localPlaybackPending = true;
            if (sendNow)
            {
                lastSeekSentMs = nowMs;
                seekRequestPending = false;
            }
            else
            {
                pendingSeekFraction = requested;
                seekRequestPending = true;
            }
        }
        resolveDisplayedPlayhead (nowMs);
        repaint();
    }

    void servicePendingSeek (double nowMs)
    {
        if (! seekRequestPending || nowMs - lastSeekSentMs < 30.0)
            return;
        float applied = pendingSeekFraction;
        if (onSeek != nullptr && onSeek (pendingSeekFraction, applied, true, resumeTransportAfterScrub))
        {
            seekPreviewFraction = applied;
            playAnchor.noteSeekAnchor (applied);
            lastSeekSentMs = nowMs;
            seekRequestPending = false;
        }
    }

    /** Resolves two distinct heads:
        - the cool-blue play position: where playback starts/resumes, moved by
          a click or drag here and captured at the first report of a new host
          playback run when the user started it from the DAW;
        - the bright playback head: the moving DAW transport while rolling,
          with a short optimistic hold on the local target while the host
          executes a rolling-scrub restart.
        REAPER stops calling the renderer when stopped, so the captured play
        position remains visible as the parked cursor after Stop.
    */
    void resolveDisplayedPlayhead (double nowMs)
    {
        const auto hostFraction = view.hostPlayheadFraction;
        const bool hostFresh = hostFraction >= 0.0f;
        const bool hostPlaying = view.hostPlayheadPlaying;
        const bool hostReported = view.hostCursorReported;
        const auto tolerance = view.durationSeconds > 0.0
            ? juce::jlimit (0.0004f, 0.05f, 0.15f / static_cast<float> (view.durationSeconds))
            : 0.01f;
        const auto sinceSent = nowMs - lastSeekSentMs;
        // The blue anchor resolves through a pure tracker so its startup and
        // parked-cursor rules are native-testable. A host-confirmed parked or
        // seek anchor survives the first slightly-late playback poll.
        playAnchor.update ({ hostFraction, hostFresh, hostPlaying, hostReported,
                             scrubbing, localPlaybackPending, view.durationSeconds });
        if (! scrubbing && ! hostPlaying)
            localPlaybackPending = false;

        // Resolve the white playback head.
        bool showLocalPlayback = false;
        if (localPlaybackPending)
        {
            if (scrubbing && resumeTransportAfterScrub)
            {
                showLocalPlayback = true;
            }
            else if (hostPlaying && hostFresh)
            {
                const auto distance = std::abs (hostFraction - seekPreviewFraction);
                if (distance <= tolerance)
                    localPlaybackPending = false;
                else if (sinceSent < 750.0)
                    showLocalPlayback = true;
                else
                    localPlaybackPending = false;
            }
            else if (hostPlaying)
            {
                if (sinceSent < 750.0)
                    showLocalPlayback = true;
                else
                    localPlaybackPending = false;
            }
            else
            {
                localPlaybackPending = false;
            }
        }

        if (showLocalPlayback)
        {
            view.playheadFraction = seekPreviewFraction;
            view.playheadPlaying = true;
        }
        else if (hostFresh && (hostPlaying || ! localPlaybackPending))
        {
            // With no live render callbacks a parked host cursor is unknown;
            // only the captured play-position head remains in that case.
            view.playheadFraction = hostFraction;
            view.playheadPlaying = hostPlaying;
        }
        else
        {
            view.playheadFraction = -1.0f;
            view.playheadPlaying = false;
        }

        view.playPositionFraction = playAnchor.hasAnchor
            ? (scrubbing ? seekPreviewFraction : playAnchor.anchorFraction)
            : -1.0f;
    }

    std::function<std::shared_ptr<Session>()> getSession;
    DragFileProvider getDragFile;
    SeekHandler onSeek;
    NoticeCallback onNotice;
    PillButton originalButton;
    std::vector<Row> rows;
    bool scrubbing = false;
    bool seekRequestPending = false;
    bool resumeTransportAfterScrub = false;
    bool localPlaybackPending = false;
    PlaybackAnchorState playAnchor;
    float scrubGrabOffset = 0.0f;
    float seekPreviewFraction = 0.0f;
    float pendingSeekFraction = 0.0f;
    double lastSeekSentMs = 0.0;
    int hoveredDragRow = -1;
    int pendingDragRow = -1;
    int gutter = 122;
    int rowLeft = 5;
    int rowRight = 0;
    int dividerX = 0;
    int stripX = 0;
    int plotLeft = 128;
    int plotWidth = 0;
};

/** Compact toolbar model selector. Installed/selected state is shown by the
    same restrained underline used by audio-workstation mode tabs.
*/
class ModelTab final : public juce::Button
{
public:
    ModelTab (const juce::String& label, std::function<void()> clickCallback)
        : juce::Button (label), onClickCallback (std::move (clickCallback))
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
        onClick = [this] { if (onClickCallback) onClickCallback(); };
    }

    void update (const ModelView& newView, bool isSelected)
    {
        if (newView.installed == view.installed && newView.downloading == view.downloading
            && newView.verifying == view.verifying && newView.preparing == view.preparing
            && std::abs (newView.progress - view.progress) < 0.001f && isSelected == selected
            && newView.message == view.message && newView.info.id == view.info.id)
            return;
        view = newView;
        selected = isSelected;
        repaint();
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (1.0f, 2.0f);
        auto fill = selected ? juce::Colour (0xff2b3138) : juce::Colour (0xff1c2024);
        if (hovered && ! selected)
            fill = juce::Colour (0xff282d33);
        if (down)
            fill = fill.darker (0.10f);
        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 3.0f);
        g.setColour (selected ? juce::Colour (0xff4a555f) : juce::Colour (0xff2d343b));
        g.drawRoundedRectangle (bounds.reduced (0.5f), 3.0f, 1.0f);

        const auto failed = ! view.installed && ! view.preparing && view.message.isNotEmpty() && ! view.message.containsIgnoreCase ("cancelled");
        g.setColour ((view.installed || selected ? textPrimary : textSecondary).withMultipliedAlpha (failed ? 0.82f : 1.0f));
        g.setFont (uiFont (11.4f, selected));
        g.drawFittedText (getButtonText(), getLocalBounds().reduced (8, 0), juce::Justification::centred, 1, 0.84f);

        const auto progressActive = view.downloading || view.verifying || view.preparing;
        if (selected)
        {
            g.setColour (coral);
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 2.0f, bounds.getWidth() - 14.0f, 2.0f);
        }
        if (progressActive)
        {
            const auto fraction = view.verifying ? 0.5f : juce::jlimit (0.0f, 1.0f, static_cast<float> (view.progress));
            g.setColour (juce::Colour (0xff16191c));
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 3.0f, bounds.getWidth() - 14.0f, 2.0f);
            g.setColour (coral);
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 3.0f, (bounds.getWidth() - 14.0f) * fraction, 2.0f);
        }
        else if (view.installed && ! selected)
        {
            g.setColour (mint.withAlpha (0.72f));
            g.fillEllipse (bounds.getRight() - 12.0f, bounds.getCentreY() - 2.0f, 4.0f, 4.0f);
        }
        if (failed)
        {
            g.setColour (errorRed);
            g.fillEllipse (bounds.getRight() - 12.0f, bounds.getCentreY() - 2.0f, 4.0f, 4.0f);
        }
    }

private:
    ModelView view;
    bool selected = false;
    std::function<void()> onClickCallback;
};

/** Primary navigation tab for a model group. It sits inline before the model
    tabs and uses a borderless underline treatment so it reads as the parent
    category of the boxed model tabs that follow it.
*/
class GroupTab final : public juce::Button
{
public:
    GroupTab (const juce::String& label,
              const juce::String& description,
              std::function<void()> clickCallback)
        : juce::Button (label), onClickCallback (std::move (clickCallback))
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
        setTooltip (description);
        onClick = [this] { if (onClickCallback) onClickCallback(); };
    }

    void setSelected (bool shouldBeSelected)
    {
        if (selected == shouldBeSelected)
            return;
        selected = shouldBeSelected;
        repaint();
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (1.0f, 2.0f);
        if (hovered || down)
        {
            g.setColour (controlHover.withMultipliedAlpha (selected ? 0.38f : (down ? 0.82f : 0.58f)));
            g.fillRoundedRectangle (bounds, 3.0f);
        }

        g.setColour (selected ? textPrimary : (hovered ? textPrimary.withAlpha (0.9f) : textSecondary));
        g.setFont (uiFont (11.3f, selected));
        g.drawFittedText (getButtonText(), getLocalBounds().reduced (6, 0), juce::Justification::centred, 1, 0.86f);

        if (selected)
        {
            g.setColour (coral);
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 2.0f, bounds.getWidth() - 14.0f, 2.0f);
        }
        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.55f));
            g.drawRoundedRectangle (getLocalBounds().toFloat().reduced (2.0f), 2.5f, 1.0f);
        }
    }

private:
    bool selected = false;
    std::function<void()> onClickCallback;
};

/** Header tab for the additive ensemble mode. It reuses the same restrained
    underline and status-dot language as the model tabs.
*/
class EnsembleTab final : public juce::Button
{
public:
    EnsembleTab (const juce::String& label, std::function<void()> clickCallback)
        : juce::Button (label), onClickCallback (std::move (clickCallback))
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
        onClick = [this] { if (onClickCallback) onClickCallback(); };
    }

    void update (bool isSelected, bool isInstalled, bool isInstalling, float installProgress)
    {
        const auto nextProgress = juce::jlimit (0.0f, 1.0f, installProgress);
        if (isSelected == selected && isInstalled == ready && isInstalling == working
            && std::abs (nextProgress - progress) < 0.001f)
            return;
        selected = isSelected;
        ready = isInstalled;
        working = isInstalling;
        progress = nextProgress;
        repaint();
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (1.0f, 2.0f);
        auto fill = selected ? juce::Colour (0xff2b3138) : juce::Colour (0xff1c2024);
        if (hovered && ! selected)
            fill = juce::Colour (0xff282d33);
        if (down)
            fill = fill.darker (0.10f);
        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 3.0f);
        g.setColour (selected ? juce::Colour (0xff4a555f) : juce::Colour (0xff2d343b));
        g.drawRoundedRectangle (bounds.reduced (0.5f), 3.0f, 1.0f);

        g.setColour ((ready || selected ? textPrimary : textSecondary).withAlpha (0.96f));
        g.setFont (uiFont (11.4f, selected));
        g.drawFittedText (getButtonText(), getLocalBounds().reduced (8, 0), juce::Justification::centred, 1, 0.84f);

        if (selected)
        {
            g.setColour (coral);
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 2.0f, bounds.getWidth() - 14.0f, 2.0f);
        }
        if (working)
        {
            g.setColour (juce::Colour (0xff16191c));
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 3.0f, bounds.getWidth() - 14.0f, 2.0f);
            g.setColour (coral);
            g.fillRect (bounds.getX() + 7.0f, bounds.getBottom() - 3.0f, (bounds.getWidth() - 14.0f) * progress, 2.0f);
        }
        else if (ready && ! selected)
        {
            g.setColour (mint.withAlpha (0.72f));
            g.fillEllipse (bounds.getRight() - 12.0f, bounds.getCentreY() - 2.0f, 4.0f, 4.0f);
        }
    }

private:
    bool selected = false;
    bool ready = false;
    bool working = false;
    float progress = 0.0f;
    std::function<void()> onClickCallback;
};

/** One editable model source inside the Sources sheet. Shows the pinned size
    and SHA-256 prefix so a mirror can be checked before a large download.
*/
class ModelSourceRow final : public juce::Component
{
public:
    ModelSourceRow (const ModelInfo& modelInfo, std::function<void()> changed)
        : info (modelInfo),
          onChanged (std::move (changed)),
          resetButton ("Reset", PillButton::Style::Ghost)
    {
        urlEditor.setMultiLine (false);
        urlEditor.setReturnKeyStartsNewLine (false);
        urlEditor.setSelectAllWhenFocused (true);
        urlEditor.setIndents (8, 6);
        urlEditor.setFont (monoFont (10.1f));
        urlEditor.setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff121518));
        urlEditor.setColour (juce::TextEditor::textColourId, textPrimary);
        urlEditor.setColour (juce::TextEditor::outlineColourId, border);
        urlEditor.setColour (juce::TextEditor::focusedOutlineColourId, coral);
        urlEditor.setColour (juce::TextEditor::highlightColourId, coral.withAlpha (0.30f));
        urlEditor.setColour (juce::TextEditor::highlightedTextColourId, textPrimary);
        urlEditor.setColour (juce::CaretComponent::caretColourId, coral);
        urlEditor.setTitle ("Download source for " + info.name);
        urlEditor.setDescription ("URL serving the exact pinned " + info.name + " checkpoint");
        urlEditor.setTooltip (info.name + " must be the exact pinned checkpoint.\nSize: "
                              + juce::String (info.weightSizeBytes) + " bytes\nSHA-256: " + info.weightSha256
                              + "\nA mirror URL must serve a byte-identical file.");
        urlEditor.onTextChange = [this]
        {
            if (updating)
                return;
            updateResetState();
            clearError();
            if (onChanged != nullptr)
                onChanged();
            repaint();
        };
        urlEditor.onReturnKey = [this]
        {
            if (onSaveRequested != nullptr)
                onSaveRequested();
        };
        urlEditor.onEscapeKey = [this]
        {
            if (onCancelRequested != nullptr)
                onCancelRequested();
        };
        resetButton.setTooltip ("Restore the default publisher URL for " + info.name);
        resetButton.onClick = [this]
        {
            setUrl (defaultUrl);
            clearError();
            if (onChanged != nullptr)
                onChanged();
        };
        addAndMakeVisible (urlEditor);
        addAndMakeVisible (resetButton);
    }

    void setModel (const ModelSourceSetting& setting)
    {
        savedUrl = setting.effectiveUrl;
        defaultUrl = setting.defaultUrl;
        customSaved = setting.custom;
        setUrl (savedUrl);
        clearError();
        repaint();
    }

    void setUrl (const juce::String& url)
    {
        updating = true;
        urlEditor.setText (url, false);
        urlEditor.setCaretPosition (0);
        updating = false;
        updateResetState();
        repaint();
    }

    juce::String getUrl() const { return urlEditor.getText().trim(); }
    juce::String getSavedUrl() const { return savedUrl; }
    juce::String getDefaultUrl() const { return defaultUrl; }
    const juce::String& getModelId() const { return info.id; }

    void setError (const juce::String& message)
    {
        error = message;
        hasError = message.isNotEmpty();
        resized();
        repaint();
    }

    void clearError()
    {
        if (! hasError && error.isEmpty())
            return;
        error.clear();
        hasError = false;
        resized();
        repaint();
    }

    void focusEditor()
    {
        urlEditor.grabKeyboardFocus();
        urlEditor.selectAll();
    }

    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        const auto current = ModelManager::normaliseModelSourceUrl (getUrl());
        const auto fallback = ModelManager::normaliseModelSourceUrl (defaultUrl);
        const bool customNow = current.isNotEmpty() && current != fallback;
        g.setColour (juce::Colour (0xff20252a));
        g.fillRoundedRectangle (bounds, 4.0f);
        g.setColour (hasError ? errorRed.withAlpha (0.82f) : (customNow ? coral.withAlpha (0.58f) : border));
        g.drawRoundedRectangle (bounds, 4.0f, 1.0f);
        if (customNow)
        {
            g.setColour (coral.withAlpha (0.90f));
            g.fillRoundedRectangle (bounds.withWidth (2.5f), 1.25f);
        }

        const int metaWidth = juce::jlimit (200, 300, getWidth() / 3);
        g.setColour (textPrimary);
        g.setFont (uiFont (12.0f, true));
        g.drawFittedText (info.name, 14, 6, metaWidth - 4, 18, juce::Justification::centredLeft, 1, 0.86f);

        const auto shortHash = info.weightSha256.substring (0, 10) + "..."
                             + info.weightSha256.substring (juce::jmax (0, info.weightSha256.length() - 6));
        g.setColour (textSecondary.withAlpha (0.86f));
        g.setFont (uiFont (9.1f, false));
        g.drawFittedText (info.sizeLabel() + "  /  SHA-256 " + shortHash,
                          14, 25, metaWidth - 2, 15, juce::Justification::centredLeft, 1, 0.86f);
        g.setColour ((customNow ? coral : textSecondary).withAlpha (customNow ? 0.95f : 0.66f));
        g.setFont (uiFont (9.0f, customNow && customSaved));
        g.drawFittedText (customNow ? (customSaved ? "Custom source" : "Custom source (unsaved)")
                                    : "Default publisher source",
                          14, 40, metaWidth - 2, 14, juce::Justification::centredLeft, 1, 0.86f);

        if (hasError)
        {
            const int editorX = 12 + metaWidth + 14;
            const int resetX = getWidth() - 12 - 64;
            g.setColour (errorRed.withAlpha (0.96f));
            g.setFont (uiFont (9.2f, false));
            g.drawFittedText (error, editorX, getHeight() - 21, juce::jmax (80, resetX - editorX), 15,
                              juce::Justification::centredLeft, 1, 0.82f);
        }
    }

    void resized() override
    {
        const int metaWidth = juce::jlimit (200, 300, juce::jmax (1, getWidth()) / 3);
        const int editorX = 12 + metaWidth + 14;
        constexpr int editorHeight = 28;
        constexpr int resetWidth = 64;
        const int resetX = getWidth() - 12 - resetWidth;
        const int editorY = juce::jmax (6, (getHeight() - editorHeight) / 2 - (hasError ? 7 : 0));
        urlEditor.setBounds (editorX, editorY, juce::jmax (80, resetX - 10 - editorX), editorHeight);
        resetButton.setBounds (resetX, editorY + (editorHeight - 26) / 2, resetWidth, 26);
    }

    std::function<void()> onSaveRequested;
    std::function<void()> onCancelRequested;

private:
    void updateResetState()
    {
        resetButton.setEnabled (ModelManager::normaliseModelSourceUrl (urlEditor.getText())
                                != ModelManager::normaliseModelSourceUrl (defaultUrl));
    }

    const ModelInfo& info;
    std::function<void()> onChanged;
    juce::TextEditor urlEditor;
    PillButton resetButton;
    juce::String savedUrl;
    juce::String defaultUrl;
    juce::String error;
    bool customSaved = false;
    bool hasError = false;
    bool updating = false;
};

/** Full-editor overlay for choosing a download source per model. Changes are
    staged in the rows and persisted as one validated batch on Save.
*/
class ModelSourcesPanel final : public juce::Component
{
public:
    std::function<void()> onSaved;
    std::function<void()> onClosed;

    explicit ModelSourcesPanel (std::function<std::shared_ptr<Session>()> sessionProvider)
        : getSession (std::move (sessionProvider)),
          resetAllButton ("Reset all", PillButton::Style::Ghost),
          cancelButton ("Cancel", PillButton::Style::Secondary),
          saveButton ("Save", PillButton::Style::Primary)
    {
        setWantsKeyboardFocus (true);
        for (const auto& info : ModelCatalog::all())
        {
            auto row = std::make_unique<ModelSourceRow> (info, [this] { rowEdited(); });
            row->onSaveRequested = [this] { commitAndClose(); };
            row->onCancelRequested = [this] { cancel(); };
            addAndMakeVisible (*row);
            rows.push_back (std::move (row));
        }
        addAndMakeVisible (resetAllButton);
        addAndMakeVisible (cancelButton);
        addAndMakeVisible (saveButton);
        resetAllButton.onClick = [this]
        {
            for (auto& row : rows)
            {
                row->clearError();
                row->setUrl (row->getDefaultUrl());
            }
            updateDirtyState();
            setFooterMessage ("Defaults restored in the editor. Choose Save to apply them.", false, true);
            repaint();
        };
        cancelButton.onClick = [this] { cancel(); };
        saveButton.onClick = [this] { commitAndClose(); };
        footerMessage = defaultFooterMessage();
    }

    void open()
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        if (session == nullptr)
            return;
        const auto sources = session->getModelSources();
        for (auto& row : rows)
        {
            for (const auto& setting : sources)
            {
                if (setting.modelId == row->getModelId())
                {
                    row->setModel (setting);
                    break;
                }
            }
        }
        footerMessage = defaultFooterMessage();
        footerIsError = false;
        footerIsInfo = false;
        updateDirtyState();
        setVisible (true);
        toFront (true);
        grabKeyboardFocus();
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (bgDeep);
        auto bounds = getLocalBounds();
        const auto header = bounds.removeFromTop (headerHeight);
        const auto footer = bounds.removeFromBottom (footerHeight);

        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (header);
        g.setColour (borderSoft);
        g.fillRect (header.getX(), header.getBottom() - 1, header.getWidth(), 1);
        g.setColour (textPrimary);
        g.setFont (uiFont (16.5f, true));
        g.drawText ("Download sources", 24, 12, header.getWidth() - 48, 25,
                    juce::Justification::centredLeft, false);
        g.setColour (textSecondary.withAlpha (0.86f));
        g.setFont (uiFont (10.3f, false));
        g.drawFittedText ("Choose a per-model mirror or local server URL. Stemline still verifies the pinned size and SHA-256 before installing.",
                          24, 38, header.getWidth() - 48, 17, juce::Justification::centredLeft, 1, 0.88f);

        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (footer);
        g.setColour (borderSoft);
        g.fillRect (footer.getX(), footer.getY(), footer.getWidth(), 1);

        const int messageLeft = resetAllButton.getRight() + 16;
        const int messageRight = cancelButton.getX() - 16;
        if (messageRight > messageLeft)
        {
            g.setColour (footerIsError ? errorRed : (footerIsInfo ? mint : textSecondary.withAlpha (0.78f)));
            g.setFont (uiFont (9.6f, footerIsError));
            g.drawFittedText (footerMessage,
                              { messageLeft, footer.getY(), messageRight - messageLeft, footerHeight },
                              juce::Justification::centredLeft, 1, 0.84f);
        }
    }

    void resized() override
    {
        auto bounds = getLocalBounds();
        bounds.removeFromTop (headerHeight);
        auto footer = bounds.removeFromBottom (footerHeight);
        const int buttonY = footer.getY() + (footerHeight - 30) / 2;
        constexpr int saveWidth = 104;
        constexpr int cancelWidth = 72;
        constexpr int resetWidth = 112;
        saveButton.setBounds (footer.getRight() - 24 - saveWidth, buttonY, saveWidth, 30);
        cancelButton.setBounds (saveButton.getX() - 8 - cancelWidth, buttonY, cancelWidth, 30);
        resetAllButton.setBounds (footer.getX() + 24, buttonY, resetWidth, 30);

        const auto content = bounds.reduced (24, 8);
        const int rowCount = static_cast<int> (rows.size());
        if (rowCount <= 0)
            return;
        constexpr int gap = 6;
        const int usable = juce::jmax (40, content.getHeight() - gap * (rowCount - 1));
        const int rowHeight = juce::jlimit (54, 74, usable / rowCount);
        int y = content.getY();
        for (auto& row : rows)
        {
            row->setBounds (content.getX(), y, content.getWidth(), rowHeight);
            y += rowHeight + gap;
        }
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey)
        {
            cancel();
            return true;
        }
        return false;
    }

private:
    static juce::String defaultFooterMessage()
    {
        return "Changes apply to future downloads. Installed models stay usable.";
    }

    void setFooterMessage (const juce::String& message, bool error, bool info = false)
    {
        footerMessage = message;
        footerIsError = error;
        footerIsInfo = info;
        repaint();
    }

    void updateDirtyState()
    {
        bool dirty = false;
        bool anyCustom = false;
        for (const auto& row : rows)
        {
            const auto current = ModelManager::normaliseModelSourceUrl (row->getUrl());
            const auto saved = ModelManager::normaliseModelSourceUrl (row->getSavedUrl());
            const auto fallback = ModelManager::normaliseModelSourceUrl (row->getDefaultUrl());
            if (current != saved)
                dirty = true;
            if (current.isNotEmpty() && current != fallback)
                anyCustom = true;
        }
        saveButton.setEnabled (dirty);
        resetAllButton.setEnabled (anyCustom);
    }

    void rowEdited()
    {
        updateDirtyState();
        setFooterMessage (defaultFooterMessage(), false);
    }

    void cancel()
    {
        for (auto& row : rows)
            row->clearError();
        close();
    }

    void close()
    {
        if (! isVisible())
            return;
        setVisible (false);
        if (onClosed != nullptr)
            onClosed();
    }

    void commitAndClose()
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        if (session == nullptr)
            return;
        std::map<juce::String, juce::String> requested;
        ModelSourceRow* firstBad = nullptr;
        for (auto& row : rows)
        {
            row->clearError();
            const auto url = row->getUrl();
            requested[row->getModelId()] = url;
            if (url.isEmpty())
                continue;
            juce::String reason;
            if (! ModelManager::isValidModelSourceUrl (url, &reason))
            {
                row->setError (reason.isNotEmpty() ? reason : juce::String ("Invalid download URL."));
                if (firstBad == nullptr)
                    firstBad = row.get();
            }
        }
        if (firstBad != nullptr)
        {
            setFooterMessage ("Fix the highlighted source before saving.", true);
            firstBad->focusEditor();
            return;
        }
        juce::String error;
        if (! session->setModelSources (requested, &error))
        {
            setFooterMessage (error.isNotEmpty() ? error : juce::String ("Could not save model sources."), true);
            return;
        }
        close();
        if (onSaved != nullptr)
            onSaved();
    }

    static constexpr int headerHeight = 66;
    static constexpr int footerHeight = 58;
    std::function<std::shared_ptr<Session>()> getSession;
    std::vector<std::unique_ptr<ModelSourceRow>> rows;
    PillButton resetAllButton;
    PillButton cancelButton;
    PillButton saveButton;
    juce::String footerMessage;
    bool footerIsError = false;
    bool footerIsInfo = false;
};

/** A stem inclusion toggle inside the mixdown builder. Included stems are
    tinted with their signal hue and carry a tick; excluded stems recede so it
    is obvious they will be left out of the rendered track.
*/
class StemChoiceChip final : public juce::Button
{
public:
    StemChoiceChip (const juce::String& idIn,
                    const juce::String& label,
                    juce::Colour hue,
                    std::function<void()> toggled)
        : juce::Button (label), stemId (idIn), signalColour (hue), onToggled (std::move (toggled))
    {
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
        setName ((included ? "Included in mix: " : "Left out of mix: ") + label);
        setTitle ("Include " + label + " in mix");
        setDescription ("Toggle whether " + label + " is summed into the custom mix");
        setHelpText ("Checked means " + label + " is included in the custom mix.");
        // A checkable button exposes selected state (and an accessible toggle
        // action) while the visual design remains a stem chip with a tick.
        setToggleable (true);
        setToggleState (included, juce::dontSendNotification);
        onClick = [this]
        {
            if (onToggled != nullptr)
                onToggled();
        };
    }

    const juce::String& getId() const noexcept { return stemId; }
    bool isIncluded() const noexcept { return included; }

    void setIncluded (bool shouldInclude)
    {
        const bool changed = included != shouldInclude;
        included = shouldInclude;
        setToggleState (included, juce::dontSendNotification);
        setName ((included ? "Included in mix: " : "Left out of mix: ") + getButtonText());
        if (changed)
            repaint();
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        const auto enabled = isEnabled();
        auto fill = included ? juce::Colour (0xff272c32).interpolatedWith (signalColour, 0.24f)
                             : juce::Colour (0xff1a1d21);
        if (hovered)
            fill = fill.brighter (included ? 0.09f : 0.16f);
        if (down)
            fill = fill.darker (0.10f);
        fill = fill.withMultipliedAlpha (enabled ? 1.0f : 0.52f);

        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 4.0f);
        g.setColour ((included ? signalColour.withAlpha (0.84f) : juce::Colour (0xff3a424b))
                         .withMultipliedAlpha (enabled ? 1.0f : 0.48f));
        g.drawRoundedRectangle (bounds, 4.0f, 1.0f);

        const auto boxSize = 11.0f;
        const auto boxX = bounds.getX() + 10.0f;
        const auto boxY = bounds.getCentreY() - boxSize * 0.5f;
        const auto box = juce::Rectangle<float> (boxX, boxY, boxSize, boxSize);
        if (included)
        {
            g.setColour (signalColour.withMultipliedAlpha (enabled ? 0.96f : 0.45f));
            g.fillRoundedRectangle (box, 2.5f);
            juce::Path tick;
            tick.startNewSubPath (boxX + 2.4f, boxY + 5.6f);
            tick.lineTo (boxX + 4.8f, boxY + 8.0f);
            tick.lineTo (boxX + 8.8f, boxY + 3.0f);
            g.setColour (juce::Colour (0xff121518).withMultipliedAlpha (enabled ? 0.94f : 0.45f));
            g.strokePath (tick, juce::PathStrokeType (1.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
        else
        {
            g.setColour (textSecondary.withAlpha (enabled ? 0.58f : 0.30f));
            g.drawRoundedRectangle (box.reduced (0.5f), 2.0f, 1.1f);
        }

        g.setColour ((included ? textPrimary.withAlpha (0.97f) : textSecondary.withAlpha (0.68f))
                         .withMultipliedAlpha (enabled ? 1.0f : 0.55f));
        g.setFont (uiFont (11.2f, included));
        g.drawFittedText (getButtonText(), getLocalBounds().withTrimmedLeft (static_cast<int> (box.getRight() + 6.0f)).reduced (4, 0),
                          juce::Justification::centredLeft, 1, 0.84f);

        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.48f));
            g.drawRoundedRectangle (bounds.reduced (2.0f), 2.5f, 1.0f);
        }
    }

private:
    juce::String stemId;
    juce::Colour signalColour;
    std::function<void()> onToggled;
    bool included = true;
};

/** Full-width checkbox row for including the unchanged individual stems in an
    export alongside custom mixes.
*/
class IncludeStemsOption final : public juce::Button
{
public:
    IncludeStemsOption() : juce::Button ("Individual stems")
    {
        setClickingTogglesState (true);
        setToggleState (true, juce::dontSendNotification);
        setMouseCursor (juce::MouseCursor::PointingHandCursor);
        setName ("Export individual stems");
    }

    void setSubtitle (const juce::String& text)
    {
        if (subtitle != text)
        {
            subtitle = text;
            repaint();
        }
    }

    void paintButton (juce::Graphics& g, bool hovered, bool down) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        const auto on = getToggleState();
        const auto enabled = isEnabled();
        auto fill = on ? juce::Colour (0xff23292e).interpolatedWith (coral, 0.10f) : juce::Colour (0xff1d2125);
        if (hovered)
            fill = fill.brighter (0.07f);
        if (down)
            fill = fill.darker (0.09f);
        fill = fill.withMultipliedAlpha (enabled ? 1.0f : 0.55f);
        g.setColour (fill);
        g.fillRoundedRectangle (bounds, 4.0f);
        g.setColour ((on ? coral.withAlpha (0.54f) : border).withMultipliedAlpha (enabled ? 1.0f : 0.5f));
        g.drawRoundedRectangle (bounds, 4.0f, 1.0f);

        const auto box = juce::Rectangle<float> (bounds.getX() + 12.0f, bounds.getCentreY() - 6.0f, 12.0f, 12.0f);
        if (on)
        {
            g.setColour (coral.withMultipliedAlpha (enabled ? 0.96f : 0.45f));
            g.fillRoundedRectangle (box, 2.5f);
            juce::Path tick;
            tick.startNewSubPath (box.getX() + 2.7f, box.getY() + 6.1f);
            tick.lineTo (box.getX() + 5.2f, box.getY() + 8.8f);
            tick.lineTo (box.getX() + 9.6f, box.getY() + 3.3f);
            g.setColour (juce::Colour (0xff111518));
            g.strokePath (tick, juce::PathStrokeType (1.7f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }
        else
        {
            g.setColour (textSecondary.withAlpha (enabled ? 0.72f : 0.35f));
            g.drawRoundedRectangle (box.reduced (0.5f), 2.0f, 1.2f);
        }

        const auto textX = static_cast<int> (box.getRight() + 10.0f);
        const auto textWidth = getWidth() - textX - 12;
        g.setColour (textPrimary.withMultipliedAlpha (enabled ? 0.96f : 0.48f));
        g.setFont (uiFont (11.6f, true));
        g.drawFittedText ("Individual stems", textX, 6, textWidth, 18, juce::Justification::centredLeft, 1, 0.86f);
        g.setColour (textSecondary.withMultipliedAlpha (enabled ? 0.86f : 0.46f));
        g.setFont (uiFont (9.3f, false));
        g.drawFittedText (subtitle, textX, 25, textWidth, 16, juce::Justification::centredLeft, 1, 0.86f);

        if (hasKeyboardFocus (true))
        {
            g.setColour (textPrimary.withAlpha (0.45f));
            g.drawRoundedRectangle (bounds.reduced (2.0f), 2.5f, 1.0f);
        }
    }

private:
    juce::String subtitle;
};

/** One custom mix in the export list. Before export it is queued and can be
    removed. After export it shows its READY state and the whole row becomes a
    native file-drag source for the mix WAV, just like a completed stem lane.
*/
class MixExportRow final : public juce::Component
{
public:
    using NoticeCallback = std::function<void (const juce::String&, bool isError)>;
    using DragRefresh = std::function<juce::File (const juce::String& recipeId)>;

    MixExportRow (std::function<void (const juce::String&)> removeCallback,
                  NoticeCallback notice,
                  DragRefresh refreshDrag = {})
        : onRemove (std::move (removeCallback)), onNotice (std::move (notice)),
          refreshDragFile (std::move (refreshDrag)),
          removeButton ("Remove", PillButton::Style::Ghost)
    {
        addAndMakeVisible (removeButton);
        removeButton.onClick = [this]
        {
            if (onRemove != nullptr)
                onRemove (recipe.id);
        };
        removeButton.setName ("Remove " + recipe.name + " from the export list");
        removeButton.setTooltip ("Remove this mix from the export list");
        setInterceptsMouseClicks (true, true);
    }

    void setRecipe (const mixdown::Recipe& newRecipe, const juce::String& includedText)
    {
        recipe = newRecipe;
        partsText = includedText;
        ready = false;
        dragFile = juce::File();
        cachedFile = juce::File();
        updateAccessibility();
        repaint();
    }

    void setReady (const mixdown::RenderedMixdown& record)
    {
        recipe = record.recipe;
        dragFile = record.dropFile;
        cachedFile = record.cachedFile;
        peak = record.info.peak;
        sampleRate = record.info.sampleRate;
        numChannels = record.info.numChannels;
        frameCount = record.info.frameCount;
        ready = existingFile() != juce::File();
        updateAccessibility();
        resized();
        repaint();
    }

    void setBusy (bool busy)
    {
        if (busy)
            pendingDrag = false;
        removeButton.setEnabled (! busy);
    }

    void setRemoveEnabled (bool enabled) { removeButton.setEnabled (enabled); }

    const mixdown::Recipe& getRecipe() const noexcept { return recipe; }
    juce::File getDragFile() const { return existingFile(); }
    bool isReady() const noexcept { return ready; }

    void mouseMove (const juce::MouseEvent&) override
    {
        if (! ready)
            return;
        if (! hovered)
        {
            hovered = true;
            repaint();
        }
    }

    void mouseExit (const juce::MouseEvent&) override
    {
        if (! hovered)
            return;
        hovered = false;
        repaint();
    }

    void mouseDown (const juce::MouseEvent& event) override
    {
        if (! event.mods.isLeftButtonDown())
            return;
        const auto file = dragSourceFile();
        pendingDrag = ready && removeButton.isEnabled() && file != juce::File();
        if (ready && file == juce::File() && onNotice != nullptr)
            onNotice ("The saved files for \"" + recipe.name + "\" are missing. Remove it and export again.", true);
    }

    void mouseDrag (const juce::MouseEvent&) override
    {
        if (! pendingDrag)
            return;
        pendingDrag = false;
        const auto file = dragSourceFile();
        if (! ready || ! removeButton.isEnabled() || file == juce::File())
        {
            if (ready && onNotice != nullptr)
                onNotice ("The saved files for \"" + recipe.name + "\" are missing. Remove it and export again.", true);
            return;
        }
        dragFile = file;
        juce::StringArray files;
        files.add (file.getFullPathName());
        if (! juce::DragAndDropContainer::performExternalDragDropOfFiles (files, true, this))
        {
            if (onNotice != nullptr)
                onNotice ("Could not start the drag for " + recipe.name + ". Try again from the row.", true);
        }
        repaint();
    }

    void mouseUp (const juce::MouseEvent&) override { pendingDrag = false; }

    void paint (juce::Graphics& g) override
    {
        const auto bounds = getLocalBounds().toFloat().reduced (0.5f);
        const bool engaged = ready && (hovered || pendingDrag);
        auto fill = ready ? juce::Colour (0xff20262a) : juce::Colour (0xff202429);
        if (engaged)
            fill = fill.brighter (0.045f);
        drawPanel (g, bounds, fill, 4.0f, engaged ? mint.withAlpha (0.62f) : (ready ? mint.withAlpha (0.24f) : borderSoft));

        // Small stacked slices in each included stem's colour identify the
        // recipe at a glance without adding another label row.
        const auto sliceCount = juce::jmax (1, recipe.stemIds.size());
        const auto stripeX = bounds.getX() + 6.0f;
        const auto stripeTop = bounds.getY() + 7.0f;
        const auto stripeHeight = bounds.getHeight() - 14.0f;
        for (int i = 0; i < sliceCount; ++i)
        {
            const auto id = juce::isPositiveAndBelow (i, recipe.stemIds.size()) ? recipe.stemIds[i] : juce::String();
            const auto y0 = stripeTop + stripeHeight * static_cast<float> (i) / static_cast<float> (sliceCount);
            const auto y1 = stripeTop + stripeHeight * static_cast<float> (i + 1) / static_cast<float> (sliceCount);
            const auto gap = sliceCount > 1 ? 1.0f : 0.0f;
            g.setColour (waveformColour (id).withAlpha (ready ? 0.94f : 0.60f));
            g.fillRoundedRectangle (stripeX, y0 + gap * 0.5f, 2.8f, juce::jmax (1.0f, y1 - y0 - gap), 1.0f);
        }

        const auto textX = static_cast<int> (stripeX + 11.0f);
        const auto removeLeft = removeButton.getX();
        const auto statusWidth = 58;
        const auto statusX = removeLeft - 8 - statusWidth;
        const auto titleRight = statusX - 6;

        g.setColour (ready ? textPrimary.withAlpha (0.97f) : textPrimary.withAlpha (0.86f));
        g.setFont (uiFont (12.1f, true));
        g.drawFittedText (recipe.name, textX, 7, juce::jmax (40, titleRight - textX), 19,
                          juce::Justification::centredLeft, 1, 0.82f);

        g.setColour (ready ? mint.withAlpha (0.94f) : amber.withAlpha (0.72f));
        g.setFont (uiFont (7.9f, true));
        g.drawText (ready ? "READY" : "QUEUED", statusX, 8, statusWidth, 17, juce::Justification::centredRight, false);

        juce::String detail = partsText;
        if (ready)
        {
            detail += "  /  " + formatPeakReadout (peak);
        }
        else
        {
            detail += "  /  32-bit float WAV on export";
        }
        g.setColour (textSecondary.withAlpha (0.88f));
        g.setFont (uiFont (9.1f, false));
        g.drawFittedText (detail, textX, 27, juce::jmax (60, removeLeft - 8 - textX), 16,
                          juce::Justification::centredLeft, 1, 0.76f);

        if (ready)
        {
            const auto handleCentreX = static_cast<float> (getWidth()) - 23.0f;
            const auto handleCentreY = static_cast<float> (getHeight()) * 0.5f;
            if (engaged)
            {
                g.setColour (controlHover.withAlpha (0.96f));
                g.fillRoundedRectangle (handleCentreX - 8.5f, handleCentreY - 12.0f, 17.0f, 24.0f, 3.0f);
            }
            g.setColour ((engaged ? textPrimary : textSecondary).withAlpha (engaged ? 0.97f : 0.68f));
            for (int column = 0; column < 2; ++column)
                for (int plug = 0; plug < 3; ++plug)
                    g.fillEllipse (handleCentreX - 3.2f + static_cast<float> (column) * 4.2f,
                                   handleCentreY - 5.5f + static_cast<float> (plug) * 4.4f, 2.2f, 2.2f);
        }
    }

    void resized() override
    {
        constexpr int removeWidth = 62;
        constexpr int rightPad = 12;
        const auto gripArea = ready ? 32 : 0;
        removeButton.setBounds (getWidth() - rightPad - gripArea - removeWidth, (getHeight() - 24) / 2, removeWidth, 24);
        if (! ready)
            setMouseCursor (juce::MouseCursor::NormalCursor);
    }

    void enablementChanged() override
    {
        setMouseCursor (ready && isEnabled() ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
        repaint();
    }

private:
    juce::File existingFile() const
    {
        if (dragFile.existsAsFile())
            return dragFile;
        if (cachedFile.existsAsFile())
            return cachedFile;
        return {};
    }

    /** A moved drop link disappears after Finder moves it. Ask the library to
        recreate the friendly-named hard link from the cached WAV so dragging
        can move the same stem or mix to another folder again and again.
    */
    juce::File dragSourceFile()
    {
        if (! ready)
            return {};
        if (refreshDragFile != nullptr)
            if (auto refreshed = refreshDragFile (recipe.id); refreshed.existsAsFile())
            {
                dragFile = refreshed;
                return refreshed;
            }
        return existingFile();
    }

    static juce::String formatPeakReadout (float peakValue)
    {
        if (peakValue <= 0.000001f)
            return "peak -inf dBFS";
        const auto db = 20.0f * std::log10 (peakValue);
        return juce::String ("peak ") + (db > 0.05f ? "+" : "") + juce::String (db, 1) + " dBFS";
    }

    void updateAccessibility()
    {
        setName ((ready ? "Ready to drag: " : "Queued mix: ") + recipe.name);
        setDescription (partsText);
        removeButton.setName ("Remove " + recipe.name + " from the export list");
        setMouseCursor (ready ? juce::MouseCursor::DraggingHandCursor : juce::MouseCursor::NormalCursor);
    }

    mixdown::Recipe recipe;
    juce::String partsText;
    bool ready = false;
    bool hovered = false;
    bool pendingDrag = false;
    float peak = 0.0f;
    double sampleRate = 0.0;
    int numChannels = 0;
    juce::int64 frameCount = 0;
    juce::File dragFile;
    juce::File cachedFile;
    std::function<void (const juce::String&)> onRemove;
    NoticeCallback onNotice;
    DragRefresh refreshDragFile;
    PillButton removeButton;
};

/** Full-editor export sheet. The left card builds additive mixes from the
    currently loaded stems (all ticked by default). Turning a stem off updates
    the suggested name: Drums off becomes Drumless, and any other subset is
    named from the stems it leaves out. The right card stages custom mixes and
    optionally the untouched individual stems. Exporting renders every mix as
    a float WAV, copies everything to the chosen folder, and turns each ready
    mix row into a native file-drag source bound for the DAW.
*/
class ExportPanel final : public juce::Component
{
public:
    using ExportHandler = std::function<bool (const juce::File&,
                                              const std::vector<mixdown::Recipe>&,
                                              bool includeIndividualStems,
                                              std::vector<mixdown::RenderedMixdown>&,
                                              int& stemsExported,
                                              juce::String& error)>;
    using ReadyProvider = std::function<std::vector<mixdown::RenderedMixdown> (juce::String& notice)>;
    using RemoveHandler = std::function<void (const juce::String& id)>;

    std::function<void()> onClosed;
    std::function<void (const juce::String& summary)> onExported;

    ExportPanel (std::function<std::shared_ptr<Session>()> sessionProvider,
                 ExportHandler exportHandler,
                 ReadyProvider readyProvider,
                 RemoveHandler removeHandler)
        : getSession (std::move (sessionProvider)),
          runExport (std::move (exportHandler)),
          getReady (std::move (readyProvider)),
          removeReady (std::move (removeHandler)),
          addMixButton ("Add mix", PillButton::Style::Primary),
          autoNameButton ("Auto", PillButton::Style::Ghost),
          doneButton ("Done", PillButton::Style::Secondary),
          exportButton ("Export...", PillButton::Style::Primary)
    {
        setWantsKeyboardFocus (true);
        addAndMakeVisible (nameEditor);
        addAndMakeVisible (addMixButton);
        addAndMakeVisible (autoNameButton);
        addAndMakeVisible (includeStems);
        addAndMakeVisible (mixViewport);
        addAndMakeVisible (doneButton);
        addAndMakeVisible (exportButton);

        nameEditor.setMultiLine (false);
        nameEditor.setReturnKeyStartsNewLine (false);
        nameEditor.setSelectAllWhenFocused (false);
        nameEditor.setIndents (10, 7);
        nameEditor.setInputRestrictions (72);
        nameEditor.setFont (uiFont (12.2f, false));
        nameEditor.setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff121518));
        nameEditor.setColour (juce::TextEditor::textColourId, textPrimary);
        nameEditor.setColour (juce::TextEditor::outlineColourId, juce::Colour (0xff3a424b));
        nameEditor.setColour (juce::TextEditor::focusedOutlineColourId, coral);
        nameEditor.setColour (juce::TextEditor::highlightColourId, coral.withAlpha (0.30f));
        nameEditor.setColour (juce::TextEditor::highlightedTextColourId, textPrimary);
        nameEditor.setColour (juce::CaretComponent::caretColourId, coral);
        nameEditor.setTitle ("Mix name");
        nameEditor.setDescription ("Name used for the custom mix file");
        nameEditor.setTooltip ("Name of the mixed WAV file. It follows your stem choices until you edit it.");
        nameEditor.onTextChange = [this] { nameEdited(); };
        nameEditor.onReturnKey = [this]
        {
            if (addMixButton.isEnabled())
                addMix();
        };
        nameEditor.onEscapeKey = [this] { close(); };

        addMixButton.setTooltip ("Add this custom mix to the export list");
        addMixButton.onClick = [this] { addMix(); };
        autoNameButton.setTooltip ("Use the name suggested by the selected stems");
        autoNameButton.onClick = [this]
        {
            nameManuallyEdited = false;
            updateAutoName();
            setFooterMessage (defaultFooterMessage(), false);
            updateControls();
        };
        includeStems.onClick = [this]
        {
            updateControls();
            repaint();
        };

        mixViewport.setViewedComponent (&rowsHolder, false);
        mixViewport.setScrollBarsShown (true, false);
        mixViewport.setScrollBarThickness (7);
        mixViewport.setOpaque (false);
        mixViewport.getVerticalScrollBar().setColour (juce::ScrollBar::thumbColourId, juce::Colour (0xff4a545e));
        mixViewport.getVerticalScrollBar().setColour (juce::ScrollBar::trackColourId, juce::Colour (0xff181b1f));
        mixViewport.getVerticalScrollBar().setColour (juce::ScrollBar::backgroundColourId, juce::Colours::transparentBlack);
        rowsHolder.setOpaque (false);

        doneButton.onClick = [this] { close(); };
        exportButton.onClick = [this] { chooseDestination(); };
    }

    /** Defensive export-sheet generation guard. Automatic re-blend is already
        deferred while this sheet is open; if anything else changes the cache
        underneath it (for example another host action), rebuild from the new
        generation and explain instead of exporting stale recipes.
    */
    bool ensureUnchangedGeneration()
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        const auto generation = session != nullptr ? session->getCacheGeneration() : 0;
        if (generation == openedGeneration)
            return true;
        open();
        setFooterMessage ("The loaded result changed while this sheet was open. READY mixes were refreshed; review and export again.", true);
        return false;
    }

    void open()
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        const auto cache = session != nullptr ? session->getRenderCache() : nullptr;
        if (cache == nullptr || cache->stems.empty())
            return;

        clipName = session->getClipInfo().name;
        openedGeneration = session->getCacheGeneration();
        rebuilding = true;
        for (auto& chip : chips)
            removeChildComponent (chip.get());
        chips.clear();
        clearRows();
        includedIds.clear();

        std::vector<const StemBuffer*> ordered;
        for (const auto& stem : cache->stems)
            ordered.push_back (&stem);
        std::stable_sort (ordered.begin(), ordered.end(), [] (const StemBuffer* a, const StemBuffer* b)
        {
            return a->mixIndex < b->mixIndex;
        });
        for (const auto* stem : ordered)
        {
            const auto label = stem->label.isNotEmpty() ? stem->label : displayStemName (stem->id);
            auto chip = std::make_unique<StemChoiceChip> (stem->id, label, stemColour (stem->id), [this, id = stem->id]
            {
                toggleStem (id);
            });
            addAndMakeVisible (*chip);
            chips.push_back (std::move (chip));
            includedIds.add (stem->id);
        }

        includeStems.setToggleState (true, juce::dontSendNotification);
        includeStems.setSubtitle (juce::String (static_cast<int> (ordered.size()))
                                  + (ordered.size() == 1 ? " unchanged WAV" : " unchanged WAVs")
                                  + "  /  " + clipDisplayLabel());
        nameManuallyEdited = false;
        updatingName = false;
        updateAutoName();
        autoNameButton.setButtonLabel ("Auto");

        juce::String readyNotice;
        if (getReady != nullptr)
        {
            for (const auto& record : getReady (readyNotice))
                addReadyRow (record);
        }

        busy = false;
        rebuilding = false;
        footerIsError = readyNotice.containsIgnoreCase ("missing") || readyNotice.containsIgnoreCase ("Could not");
        footerIsInfo = readyNotice.isNotEmpty() && ! footerIsError;
        if (readyNotice.isNotEmpty())
        {
            footerMessage = readyNotice;
            if (hasReadyRows())
                footerMessage += " Remaining READY mixes are still available.";
        }
        else
        {
            footerMessage = hasReadyRows() ? "Drag a READY mix into your DAW, or add another and export again."
                                           : defaultFooterMessage();
        }
        refreshResultNotice();
        setVisible (true);
        toFront (true);
        grabKeyboardFocus();
        resized();
        updateControls();
        repaint();
    }

    /** Keeps the loaded-result notice in sync while the sheet is visible. The
        editor defers automatic re-blends until the sheet closes, so a pending
        target presented here stays unapplied for the lifetime of the sheet.
    */
    void refreshResultNotice()
    {
        const auto notice = pendingTargetNotice();
        if (notice == resultNotice)
            return;
        resultNotice = notice;
        resized();
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (bgDeep);
        const auto width = static_cast<float> (getWidth());
        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (0.0f, 0.0f, width, static_cast<float> (headerHeight));
        g.setColour (borderSoft);
        g.fillRect (0.0f, static_cast<float> (headerHeight - 1), width, 1.0f);
        g.setColour (textPrimary);
        g.setFont (uiFont (16.5f, true));
        g.drawText ("Export WAVs & mixes", 24, 11, getWidth() - 48, 25, juce::Justification::centredLeft, false);
        g.setColour (textSecondary.withAlpha (0.86f));
        g.setFont (uiFont (10.3f, false));
        g.drawFittedText ("Leave stems out to create Drumless, Bassless or any custom mix. Export the files, then drag any READY mix straight into your DAW.",
                          24, 38, getWidth() - 48, 17, juce::Justification::centredLeft, 1, 0.88f);

        if (! resultNotice.isEmpty() && ! noticeRect.isEmpty())
        {
            drawPanel (g, noticeRect.toFloat(), juce::Colour (0xff2a2418), 5.0f, amber.withAlpha (0.62f));
            g.setColour (amber);
            g.fillEllipse (static_cast<float> (noticeRect.getX() + 13),
                           static_cast<float> (noticeRect.getCentreY() - 3), 6.0f, 6.0f);
            g.setColour (juce::Colour (0xfff1d9a8));
            g.setFont (uiFont (10.0f, false));
            g.drawFittedText (resultNotice, noticeRect.withTrimmedLeft (30).withTrimmedRight (14),
                              juce::Justification::centredLeft, 2, 0.84f);
        }

        if (! builderRect.isEmpty())
        {
            drawPanel (g, builderRect.toFloat(), panel, 6.0f, border);
            g.setColour (coral.withAlpha (0.94f));
            g.setFont (uiFont (8.7f, true));
            g.drawText ("MIXDOWN BUILDER", builderText.getX(), builderHeadingY, builderText.getWidth(), 14,
                        juce::Justification::centredLeft, false);
            g.setColour (textPrimary);
            g.setFont (uiFont (14.2f, true));
            g.drawFittedText ("Mix stems into a new track", builderText.getX(), builderTitleY, builderText.getWidth(), 21,
                              juce::Justification::centredLeft, 1, 0.86f);
            g.setColour (textSecondary.withAlpha (0.88f));
            g.setFont (uiFont (9.7f, false));
            g.drawFittedText ("Untick any stem to leave it out. Drums off gives a Drumless mix.", builderText.getX(), builderHelperY, builderText.getWidth(), 16,
                              juce::Justification::centredLeft, 1, 0.86f);
            g.setColour (textSecondary.withAlpha (0.66f));
            g.setFont (uiFont (8.4f, true));
            g.drawText ("STEMS TO INCLUDE", builderText.getX(), builderStemsLabelY, builderText.getWidth(), 14,
                        juce::Justification::centredLeft, false);

            juce::StringArray includedLabels, excludedLabels;
            for (const auto& chip : chips)
            {
                if (chip->isIncluded())
                    includedLabels.add (chip->getButtonText());
                else
                    excludedLabels.add (chip->getButtonText());
            }
            g.setColour (textSecondary.withAlpha (0.92f));
            g.setFont (uiFont (9.6f, false));
            g.drawFittedText ("Included   " + (includedLabels.isEmpty() ? juce::String ("nothing yet") : includedLabels.joinIntoString (" + ")),
                              builderText.getX(), builderIncludedY, builderText.getWidth(), 16, juce::Justification::centredLeft, 1, 0.84f);
            g.setColour ((excludedLabels.isEmpty() ? textSecondary.withAlpha (0.72f) : amber.withAlpha (0.94f)));
            g.drawFittedText ("Leaving out   " + (excludedLabels.isEmpty() ? juce::String ("nothing") : excludedLabels.joinIntoString (" + ")),
                              builderText.getX(), builderIncludedY + 16, builderText.getWidth(), 16, juce::Justification::centredLeft, 1, 0.84f);

            g.setColour (borderSoft);
            g.fillRect (builderText.getX(), builderDividerY, builderText.getWidth(), 1);
            g.setColour (textSecondary.withAlpha (0.66f));
            g.setFont (uiFont (8.4f, true));
            g.drawText ("MIX NAME", builderText.getX(), nameLabelY, builderText.getWidth() - 64, 14,
                        juce::Justification::centredLeft, false);

            const auto typed = nameEditor.getText().trim();
            const auto nameProblem = typed.isNotEmpty() ? mixdown::mixNameError (typed) : juce::String();
            g.setColour (nameProblem.isNotEmpty() ? errorRed.withAlpha (0.90f) : textSecondary.withAlpha (0.84f));
            g.setFont (uiFont (9.5f, false));
            const auto filePreview = typed.isEmpty() ? juce::String ("Type a name to preview the mix file.")
                                                     : nameProblem.isNotEmpty() ? nameProblem
                                                     : "File   " + mixdown::outputFileName (clipName, typed);
            g.drawFittedText (filePreview, builderText.getX(), previewY, builderText.getWidth(), 16,
                              juce::Justification::centredLeft, 1, 0.82f);
            g.setColour (textSecondary.withAlpha (0.68f));
            g.setFont (uiFont (9.2f, false));
            g.drawFittedText ("Each mix sums its chosen stems at unity gain and is written as a 32-bit float WAV at the stem sample rate.",
                              builderText.getX(), builderNoteY, builderText.getWidth(), 28, juce::Justification::topLeft, 2, 0.84f);
        }

        if (! listRect.isEmpty())
        {
            drawPanel (g, listRect.toFloat(), panel, 6.0f, border);
            g.setColour (coral.withAlpha (0.94f));
            g.setFont (uiFont (8.7f, true));
            g.drawText ("EXPORT LIST", listText.getX(), listHeadingY, listText.getWidth(), 14,
                        juce::Justification::centredLeft, false);
            g.setColour (textPrimary);
            g.setFont (uiFont (14.2f, true));
            g.drawFittedText ("Stems and custom mixes", listText.getX(), listTitleY, listText.getWidth(), 21,
                              juce::Justification::centredLeft, 1, 0.86f);
            g.setColour (textSecondary.withAlpha (0.88f));
            g.setFont (uiFont (9.7f, false));
            g.drawFittedText ("Choose what to write to disk. Individual stems are optional; every custom mix below is included.", listText.getX(), listHelperY, listText.getWidth(), 16,
                              juce::Justification::centredLeft, 1, 0.86f);

            if (mixRows.empty() && ! mixViewport.getBounds().isEmpty())
            {
                const auto area = mixViewport.getBounds().toFloat();
                const auto hint = juce::Rectangle<float> (area.getX() + 2.0f, area.getY(), area.getWidth() - 4.0f, juce::jmin (area.getHeight(), 118.0f));
                g.setColour (juce::Colour (0xff181b1f));
                g.fillRoundedRectangle (hint, 4.0f);
                g.setColour (borderSoft.withAlpha (0.86f));
                g.drawRoundedRectangle (hint.reduced (0.5f), 4.0f, 1.0f);
                g.setColour (textSecondary.withAlpha (0.92f));
                g.setFont (uiFont (11.6f, true));
                g.drawFittedText ("No custom mixes yet", hint.toNearestInt().withTrimmedTop (28).withHeight (20),
                                  juce::Justification::centred, 1, 0.86f);
                g.setColour (textSecondary.withAlpha (0.78f));
                g.setFont (uiFont (9.7f, false));
                g.drawFittedText ("Turn a stem off on the left, check the suggested name, and press Add mix. For example: leave out Drums to make Drumless.",
                                  hint.toNearestInt().reduced (26, 0).withTrimmedTop (52).withHeight (40),
                                  juce::Justification::centred, 2, 0.84f);
            }
        }

        const auto footer = getLocalBounds().removeFromBottom (footerHeight);
        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (footer);
        g.setColour (borderSoft);
        g.fillRect (footer.getX(), footer.getY(), footer.getWidth(), 1);
        const int messageLeft = 24;
        const int messageRight = exportButton.getX() - 16;
        if (messageRight > messageLeft)
        {
            g.setColour (footerIsError ? errorRed : (footerIsInfo ? mint : textSecondary.withAlpha (0.80f)));
            g.setFont (uiFont (9.8f, footerIsError));
            g.drawFittedText (footerMessage, { messageLeft, footer.getY(), messageRight - messageLeft, footerHeight },
                              juce::Justification::centredLeft, 1, 0.80f);
        }
    }

    void resized() override
    {
        auto bounds = getLocalBounds();
        const bool showNotice = resultNotice.isNotEmpty();
        auto content = bounds.withTrimmedTop (headerHeight + (showNotice ? noticeHeight + 10 : 0))
                            .withTrimmedBottom (footerHeight).reduced (24, 16);
        noticeRect = showNotice ? juce::Rectangle<int> (24, headerHeight + 10,
                                                        juce::jmax (120, getWidth() - 48), noticeHeight)
                                : juce::Rectangle<int>();
        constexpr int columnGap = 18;
        const int leftWidth = juce::jlimit (340, 442, juce::roundToInt (static_cast<float> (content.getWidth()) * 0.42f));
        builderRect = { content.getX(), content.getY(), leftWidth, content.getHeight() };
        listRect = { builderRect.getRight() + columnGap, content.getY(),
                     juce::jmax (200, content.getRight() - builderRect.getRight() - columnGap), content.getHeight() };
        builderText = builderRect.reduced (18, 0);
        listText = listRect.reduced (18, 0);

        const auto footer = getLocalBounds().removeFromBottom (footerHeight);
        const int buttonY = footer.getY() + (footerHeight - 32) / 2;
        constexpr int doneWidth = 76;
        constexpr int exportWidth = 158;
        doneButton.setBounds (footer.getRight() - 24 - doneWidth, buttonY, doneWidth, 32);
        exportButton.setBounds (doneButton.getX() - 8 - exportWidth, buttonY, exportWidth, 32);

        layoutBuilder();
        layoutList();
    }

    bool keyPressed (const juce::KeyPress& key) override
    {
        if (key == juce::KeyPress::escapeKey)
        {
            close();
            return true;
        }
        return false;
    }

private:
    static constexpr int headerHeight = 66;
    static constexpr int footerHeight = 58;
    static constexpr int noticeHeight = 44;
    static constexpr int rowHeight = 58;
    static constexpr int rowGap = 7;
    static constexpr int maxMixes = 24;

    EnsembleBlendState currentEnsembleState() const
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        if (session == nullptr || ! session->isEnsembleSelected())
            return {};
        EnsembleBlendContext context;
        context.ensembleSelected = true;
        const auto settings = session->getEnsembleSettings();
        context.targetModelAId = settings.modelAId;
        context.targetModelBId = settings.modelBId;
        context.targetMix = settings.mixAmount;
        const auto cache = session->getRenderCache();
        context.loadedResult = cache.get();
        // A pending target is never applied underneath this sheet: the editor
        // defers automatic re-blends while it is open. Marking the attempt as
        // spent only keeps the state's automatic-eligible flag false.
        context.autoAttemptSpent = true;
        return evaluateEnsembleBlendState (context);
    }

    juce::String targetPairName (const EnsembleBlendState& state) const
    {
        const auto* infoA = ModelCatalog::find (state.targetModelAId);
        const auto* infoB = ModelCatalog::find (state.targetModelBId);
        const auto nameA = infoA != nullptr ? infoA->name : state.targetModelAId;
        const auto nameB = infoB != nullptr ? infoB->name : state.targetModelBId;
        return nameA + " + " + nameB;
    }

    /** Empty unless an ensemble target is pending; states plainly that export
        writes the loaded result and names both the loaded blend and the target.
    */
    juce::String pendingTargetNotice() const
    {
        const auto state = currentEnsembleState();
        if (! state.pending)
            return {};
        const auto loaded = state.loadedIsEnsemble
                                ? state.loadedModelName + " at " + formatEnsembleSplit (state.loadedMix)
                                : state.loadedModelName;
        return "Exports use the loaded result: " + loaded + ". Pending target: "
               + targetPairName (state) + " at " + formatEnsembleSplit (state.targetMix) + " (not applied).";
    }

    std::shared_ptr<const RenderCache> sessionCache() const
    {
        const auto session = getSession != nullptr ? getSession() : nullptr;
        return session != nullptr ? session->getRenderCache() : nullptr;
    }

    juce::String clipDisplayLabel() const
    {
        return clipName.isNotEmpty() ? clipName : juce::String ("Untitled clip");
    }

    juce::String defaultFooterMessage() const
    {
        return "Build one or more custom mixes on the left, then choose a folder with Export.";
    }

    void setFooterMessage (const juce::String& message, bool error, bool info = false)
    {
        footerMessage = message;
        footerIsError = error;
        footerIsInfo = info;
        repaint();
    }

    juce::String partsTextFor (const RenderCache& cache, const mixdown::Recipe& recipe) const
    {
        juce::StringArray parts;
        for (const auto& id : recipe.stemIds)
        {
            if (const auto* stem = cache.findStem (id); stem != nullptr)
                parts.add (stem->label.isNotEmpty() ? stem->label : displayStemName (id));
            else
                parts.add (displayStemName (id));
        }
        return parts.joinIntoString (" + ");
    }

    void clearRows()
    {
        for (auto& row : mixRows)
            rowsHolder.removeChildComponent (row.get());
        mixRows.clear();
        rowsHolder.setSize (juce::jmax (1, rowsHolder.getWidth()), 1);
        mixViewport.setViewPosition (0, 0);
    }

    MixExportRow* findRow (const juce::String& id) const noexcept
    {
        for (const auto& row : mixRows)
            if (row->getRecipe().id == id)
                return row.get();
        return nullptr;
    }

    bool hasReadyRows() const noexcept
    {
        for (const auto& row : mixRows)
            if (row->isReady())
                return true;
        return false;
    }

    juce::File refreshDragFileFor (const juce::String& recipeId)
    {
        if (getReady == nullptr)
            return {};
        juce::String notice;
        auto records = getReady (notice);
        for (const auto& record : records)
        {
            if (record.recipe.id != recipeId)
                continue;
            if (auto* row = findRow (recipeId))
                row->setReady (record);
            if (record.dropFile.existsAsFile())
                return record.dropFile;
            return record.cachedFile;
        }
        return {};
    }

    void addReadyRow (const mixdown::RenderedMixdown& record)
    {
        if (const auto cache = sessionCache())
        {
            auto row = std::make_unique<MixExportRow> ([this] (const juce::String& id) { scheduleRemove (id); },
                                                      [this] (const juce::String& message, bool isError) { setFooterMessage (message, isError); },
                                                      [this] (const juce::String& id) { return refreshDragFileFor (id); });
            row->setRecipe (record.recipe, partsTextFor (*cache, record.recipe));
            row->setReady (record);
            rowsHolder.addAndMakeVisible (*row);
            mixRows.push_back (std::move (row));
        }
    }

    void updateAutoName()
    {
        const auto cache = sessionCache();
        if (cache == nullptr)
            return;
        autoName = mixdown::defaultMixName (*cache, includedIds);
        if (! nameManuallyEdited)
        {
            updatingName = true;
            nameEditor.setText (autoName, false);
            updatingName = false;
        }
    }

    void toggleStem (const juce::String& id)
    {
        if (busy)
            return;
        if (includedIds.contains (id))
            includedIds.removeString (id);
        else
            includedIds.add (id);
        for (auto& chip : chips)
            chip->setIncluded (includedIds.contains (chip->getId()));
        updateAutoName();
        footerIsError = false;
        footerIsInfo = false;
        footerMessage = defaultFooterMessage();
        updateControls();
        repaint();
    }

    void nameEdited()
    {
        if (updatingName || rebuilding)
            return;
        const auto typed = nameEditor.getText().trim();
        nameManuallyEdited = typed.isNotEmpty() && typed != autoName;
        footerIsError = false;
        footerIsInfo = false;
        if (! busy)
            footerMessage = defaultFooterMessage();
        updateControls();
        ownerRepaint();
    }

    void ownerRepaint() { repaint(); }

    void updateControls()
    {
        refreshResultNotice();
        const auto cache = sessionCache();
        const bool loaded = cache != nullptr && ! chips.empty();
        const auto typedName = nameEditor.getText().trim();
        addMixButton.setEnabled (! busy && loaded && includedIds.size() > 0 && ! typedName.isEmpty()
                                 && mixdown::mixNameError (typedName).isEmpty());
        autoNameButton.setEnabled (! busy && loaded && nameEditor.getText().trim() != autoName);
        nameEditor.setEnabled (! busy && loaded);
        includeStems.setEnabled (! busy && loaded);
        for (auto& chip : chips)
        {
            chip->setEnabled (! busy && loaded);
            chip->setIncluded (includedIds.contains (chip->getId()));
        }
        for (auto& row : mixRows)
            row->setBusy (busy);

        const auto fileCount = (loaded && includeStems.getToggleState() ? static_cast<int> (cache->stems.size()) : 0)
                              + static_cast<int> (mixRows.size());
        const bool pendingLoaded = resultNotice.isNotEmpty();
        exportButton.setEnabled (! busy && loaded && fileCount > 0);
        exportButton.setButtonLabel (fileCount > 0
                                          ? (pendingLoaded ? "Export loaded (" + juce::String (fileCount) + ")..."
                                                           : "Export " + juce::String (fileCount) + (fileCount == 1 ? " file..." : " files..."))
                                          : "Export...");
        exportButton.setTooltip (pendingLoaded
                                     ? "Export the loaded result; the pending target mix is not applied."
                                     : "Export the selected stems and custom mixes from the loaded result");
        doneButton.setEnabled (! busy);
    }

    void addMix()
    {
        if (busy)
            return;
        const auto session = getSession != nullptr ? getSession() : nullptr;
        const auto cache = sessionCache();
        if (session == nullptr || cache == nullptr)
            return;
        const auto clip = session->getClipInfo().name;
        mixdown::Recipe recipe;
        recipe.id = juce::Uuid().toString();
        recipe.name = nameEditor.getText().trim();
        for (const auto& stem : cache->stems)
            if (includedIds.contains (stem.id))
                recipe.stemIds.add (stem.id);

        juce::String error;
        if (! mixdown::validateRecipe (*cache, recipe, error))
        {
            setFooterMessage (error.isNotEmpty() ? error : juce::String ("That mix cannot be added."), true);
            return;
        }
        if (static_cast<int> (mixRows.size()) >= maxMixes)
        {
            setFooterMessage ("The export list is full. Remove a mix before adding another.", true);
            return;
        }

        const auto candidateFile = mixdown::outputFileName (clip, recipe.name);
        for (const auto& row : mixRows)
        {
            if (mixdown::outputFileName (clip, row->getRecipe().name).equalsIgnoreCase (candidateFile))
            {
                setFooterMessage ("\"" + candidateFile + "\" is already in the export list. Give this mix a different name.", true);
                return;
            }
        }
        // Keep mix names distinct from stem names even when individual stems
        // are off: the drop folder uses one friendly-name namespace, and this
        // also lets the same ready mixes be exported later with stems on.
        for (const auto& stem : cache->stems)
        {
            const auto label = stem.label.isNotEmpty() ? stem.label : displayStemName (stem.id);
            if (mixdown::outputFileName (clip, label).equalsIgnoreCase (candidateFile))
            {
                setFooterMessage ("\"" + recipe.name + "\" would clash with the " + label + " stem file. Pick another mix name.", true);
                return;
            }
        }

        auto row = std::make_unique<MixExportRow> ([this] (const juce::String& id) { scheduleRemove (id); },
                                                  [this] (const juce::String& message, bool isError) { setFooterMessage (message, isError); },
                                                  [this] (const juce::String& id) { return refreshDragFileFor (id); });
        row->setRecipe (recipe, partsTextFor (*cache, recipe));
        rowsHolder.addAndMakeVisible (*row);
        mixRows.push_back (std::move (row));
        layoutRows();
        setFooterMessage ("Added \"" + recipe.name + "\" to the export list. It will be rendered when you export.", false, true);
        updateControls();
        repaint();
    }

    void scheduleRemove (const juce::String& id)
    {
        juce::Component::SafePointer<ExportPanel> safeThis (this);
        juce::MessageManager::callAsync ([safeThis, id]
        {
            if (safeThis != nullptr)
                safeThis->removeRow (id);
        });
    }

    void removeRow (const juce::String& id)
    {
        if (busy)
            return;
        for (auto it = mixRows.begin(); it != mixRows.end(); ++it)
        {
            if ((*it)->getRecipe().id != id)
                continue;
            const auto name = (*it)->getRecipe().name;
            const auto wasReady = (*it)->isReady();
            rowsHolder.removeChildComponent (it->get());
            mixRows.erase (it);
            if (wasReady && removeReady != nullptr)
                removeReady (id);
            layoutRows();
            setFooterMessage ("Removed \"" + name + "\" from the export list." + (wasReady ? " Already-exported copies in your folder were left untouched." : ""), false);
            break;
        }
        updateControls();
        repaint();
    }

    void chooseDestination()
    {
        if (busy || exportChooser != nullptr)
            return;
        if (! ensureUnchangedGeneration())
            return;
        if (! lastExportDirectory.isDirectory())
            lastExportDirectory = juce::File::getSpecialLocation (juce::File::userMusicDirectory);
        exportChooser = std::make_unique<juce::FileChooser> ("Choose a folder for the stems and custom mixes", lastExportDirectory, juce::String());
        juce::Component::SafePointer<ExportPanel> safeThis (this);
        exportChooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                                    [safeThis] (const juce::FileChooser& chooser)
                                    {
                                        if (safeThis != nullptr)
                                        {
                                            const auto folder = chooser.getResult();
                                            if (folder.isDirectory())
                                                safeThis->runChosenExport (folder);
                                        }
                                        juce::MessageManager::callAsync ([safeThis]
                                        {
                                            if (safeThis != nullptr)
                                                safeThis->exportChooser.reset();
                                        });
                                    });
    }

    void runChosenExport (const juce::File& folder)
    {
        if (busy || runExport == nullptr)
            return;
        if (! ensureUnchangedGeneration())
            return;
        std::vector<mixdown::Recipe> recipes;
        recipes.reserve (mixRows.size());
        for (const auto& row : mixRows)
            recipes.push_back (row->getRecipe());
        const bool includeIndividualStems = includeStems.getToggleState();

        busy = true;
        footerMessage = recipes.empty() ? "Exporting individual stems..." : "Rendering custom mixes and exporting files...";
        footerIsError = false;
        footerIsInfo = true;
        updateControls();

        std::vector<mixdown::RenderedMixdown> results;
        int stemsExported = 0;
        juce::String error;
        const bool ok = runExport (folder, recipes, includeIndividualStems, results, stemsExported, error);
        busy = false;
        if (ok)
        {
            for (const auto& record : results)
                if (auto* row = findRow (record.recipe.id))
                    row->setReady (record);
            lastExportDirectory = folder;
            const auto mixCount = static_cast<int> (results.size());
            auto folderLabel = folder.getFileName();
            if (folderLabel.isEmpty())
                folderLabel = folder.getFullPathName();
            juce::String summary = "Exported ";
            if (stemsExported > 0)
                summary += juce::String (stemsExported) + (stemsExported == 1 ? " stem" : " stems");
            if (stemsExported > 0 && mixCount > 0)
                summary += " and ";
            if (mixCount > 0)
                summary += juce::String (mixCount) + (mixCount == 1 ? " mix" : " mixes");
            summary += " to " + folderLabel + ".";
            if (mixCount > 0)
                summary += " Drag a READY mix into your DAW.";
            footerMessage = summary;
            footerIsError = false;
            footerIsInfo = true;
            if (onExported != nullptr)
                onExported (summary);
        }
        else
        {
            footerMessage = "Export failed: " + (error.isNotEmpty() ? error : juce::String ("Unknown error"));
            footerIsError = true;
            footerIsInfo = false;
        }
        updateControls();
        layoutRows();
        repaint();
    }

    void close()
    {
        if (busy || ! isVisible())
            return;
        setVisible (false);
        if (onClosed != nullptr)
            onClosed();
    }

    void layoutBuilder()
    {
        if (builderRect.isEmpty())
            return;
        const int x = builderText.getX();
        const int w = builderText.getWidth();
        builderHeadingY = builderRect.getY() + 15;
        builderTitleY = builderRect.getY() + 33;
        builderHelperY = builderRect.getY() + 58;
        builderStemsLabelY = builderRect.getY() + 90;

        const int chipsTop = builderRect.getY() + 109;
        int cx = x;
        int cy = chipsTop;
        for (auto& chip : chips)
        {
            const auto labelWidth = static_cast<int> (chip->getButtonText().length());
            const int chipWidth = juce::jlimit (62, 180, juce::roundToInt (static_cast<float> (labelWidth) * 6.8f + 39.0f));
            constexpr int chipHeight = 30;
            constexpr int chipGap = 8;
            if (cx > x && cx + chipWidth > x + w)
            {
                cx = x;
                cy += chipHeight + chipGap;
            }
            chip->setBounds (cx, cy, chipWidth, chipHeight);
            cx += chipWidth + chipGap;
        }
        const int chipsBottom = chips.empty() ? chipsTop : cy + 30;
        builderIncludedY = chipsBottom + 11;
        builderDividerY = builderIncludedY + 43;
        nameLabelY = builderDividerY + 12;
        nameEditor.setBounds (x, nameLabelY + 19, w, 32);
        autoNameButton.setBounds (x + w - 54, nameLabelY - 2, 54, 20);
        previewY = nameEditor.getY() + 38;
        builderNoteY = previewY + 22;
        addMixButton.setBounds (x + w - 112, builderRect.getBottom() - 18 - 32, 112, 32);
    }

    void layoutList()
    {
        if (listRect.isEmpty())
            return;
        const int x = listText.getX();
        const int w = listText.getWidth();
        listHeadingY = listRect.getY() + 15;
        listTitleY = listRect.getY() + 33;
        listHelperY = listRect.getY() + 58;
        includeStems.setBounds (x, listRect.getY() + 86, w, 54);
        const int viewportTop = includeStems.getBottom() + 10;
        const int viewportHeight = juce::jmax (40, listRect.getBottom() - 18 - viewportTop);
        mixViewport.setBounds (x, viewportTop, w, viewportHeight);
        layoutRows();
    }

    void layoutRows()
    {
        if (mixRows.empty())
        {
            rowsHolder.setSize (1, 1);
            return;
        }
        const int fullHeight = static_cast<int> (mixRows.size()) * rowHeight + (static_cast<int> (mixRows.size()) - 1) * rowGap;
        const bool needsScroll = fullHeight > mixViewport.getHeight();
        const int rowWidth = juce::jmax (120, mixViewport.getWidth() - (needsScroll ? 10 : 0));
        int y = 0;
        for (auto& row : mixRows)
        {
            row->setBounds (0, y, rowWidth, rowHeight);
            y += rowHeight + rowGap;
        }
        rowsHolder.setSize (rowWidth, fullHeight);
    }

    std::function<std::shared_ptr<Session>()> getSession;
    ExportHandler runExport;
    ReadyProvider getReady;
    RemoveHandler removeReady;
    juce::TextEditor nameEditor;
    PillButton addMixButton;
    PillButton autoNameButton;
    IncludeStemsOption includeStems;
    juce::Viewport mixViewport;
    juce::Component rowsHolder;
    PillButton doneButton;
    PillButton exportButton;
    std::unique_ptr<juce::FileChooser> exportChooser;
    std::vector<std::unique_ptr<StemChoiceChip>> chips;
    std::vector<std::unique_ptr<MixExportRow>> mixRows;
    juce::StringArray includedIds;
    juce::String clipName;
    juce::String autoName;
    juce::String footerMessage;
    juce::String resultNotice;
    juce::uint64 openedGeneration = 0;
    bool footerIsError = false;
    bool footerIsInfo = false;
    bool busy = false;
    bool rebuilding = false;
    bool updatingName = false;
    bool nameManuallyEdited = false;
    juce::File lastExportDirectory;

    juce::Rectangle<int> builderRect;
    juce::Rectangle<int> listRect;
    juce::Rectangle<int> noticeRect;
    juce::Rectangle<int> builderText;
    juce::Rectangle<int> listText;
    int builderHeadingY = 0;
    int builderTitleY = 0;
    int builderHelperY = 0;
    int builderStemsLabelY = 0;
    int builderIncludedY = 0;
    int builderDividerY = 0;
    int nameLabelY = 0;
    int previewY = 0;
    int builderNoteY = 0;
    int listHeadingY = 0;
    int listTitleY = 0;
    int listHelperY = 0;
};

} // namespace

/** The editor's implementation lives in this translation unit to keep all
    bespoke painting and control wiring out of the plug-in interface.
*/
struct EditorImpl
{
    EditorImpl (StemlineEditorView& ownerIn, EditorBackend& backendIn)
        : owner (ownerIn), backend (backendIn),
          tracks ([this] { return backend.getSession(); },
                  [this] (const juce::String& stemId, juce::String& error)
                  {
                      return backend.getStemDropFile (stemId, error);
                  },
                  [this] (float requestedFraction, float& appliedFraction, bool sendToHost, bool resumePlayback)
                  {
                      return backend.requestSeekToClipFraction (requestedFraction, appliedFraction, sendToHost, resumePlayback);
                  },
                  [this] (const juce::String& message, bool isError)
                  {
                      showToast (message, isError);
                  }),
          exportButton ("Export WAVs", PillButton::Style::Secondary),
          primaryButton ("Separate clip", PillButton::Style::Primary),
          sourcesButton ("Sources", PillButton::Style::Ghost),
          ensembleTab ("Ensemble", [this] { selectEnsemble(); })
    {
    }

    void initialise()
    {
        owner.addAndMakeVisible (tracks);
        for (const auto& group : ModelCatalog::groups())
        {
            auto tab = std::make_unique<GroupTab> (group.name, group.description,
                                                   [this, id = group.id] { selectGroup (id); });
            owner.addAndMakeVisible (*tab);
            groupTabs.push_back (std::move (tab));
        }
        for (int i = 0; i < static_cast<int> (ModelCatalog::all().size()); ++i)
        {
            const auto& info = ModelCatalog::all()[static_cast<size_t> (i)];
            auto tab = std::make_unique<ModelTab> (info.name, [this, i] { selectModel (i); });
            owner.addAndMakeVisible (*tab);
            modelTabs.push_back (std::move (tab));
        }
        owner.addAndMakeVisible (exportButton);
        owner.addAndMakeVisible (primaryButton);
        owner.addAndMakeVisible (sourcesButton);
        owner.addAndMakeVisible (ensembleTab);
        owner.addAndMakeVisible (selectorA);
        owner.addAndMakeVisible (selectorB);
        owner.addAndMakeVisible (mixSlider);
        if (const auto session = backend.getSession())
        {
            if (const auto* info = ModelCatalog::find (session->getSelectedModelId()))
                activeGroupId = info->groupId;
        }
        if (activeGroupId.isEmpty() && ! ModelCatalog::groups().empty())
            activeGroupId = ModelCatalog::groups().front().id;
        selectorA.setVisible (false);
        selectorB.setVisible (false);
        mixSlider.setVisible (false);
        exportButton.onClick = [this] { openExport(); };
        primaryButton.onClick = [this] { primaryAction(); };
        sourcesButton.setTooltip ("Choose where each model is downloaded from");
        sourcesButton.onClick = [this] { openSources(); };
        selectorA.onClick = [this] { showEnsembleMenu (true); };
        selectorB.onClick = [this] { showEnsembleMenu (false); };
        mixSlider.onMixChanged = [this] (float mix) { ensembleMixChanged (mix); };
        sourcesPanel = std::make_unique<ModelSourcesPanel> ([this] { return backend.getSession(); });
        sourcesPanel->onSaved = [this]
        {
            showToast ("Download sources saved");
            refresh();
            owner.repaint();
        };
        sourcesPanel->onClosed = [this]
        {
            sourcesButton.grabKeyboardFocus();
            owner.repaint();
        };
        owner.addAndMakeVisible (*sourcesPanel);
        sourcesPanel->setVisible (false);
        exportPanel = std::make_unique<ExportPanel> (
            [this] { return backend.getSession(); },
            [this] (const juce::File& folder,
                    const std::vector<mixdown::Recipe>& recipes,
                    bool includeIndividualStems,
                    std::vector<mixdown::RenderedMixdown>& rendered,
                    int& stemsExported,
                    juce::String& error)
            {
                return backend.exportMixdownsTo (folder, recipes, includeIndividualStems, rendered, stemsExported, error);
            },
            [this] (juce::String& notice) { return backend.getRenderedMixdowns (&notice); },
            [this] (const juce::String& id) { backend.removeRenderedMixdown (id); });
        exportPanel->onExported = [this] (const juce::String& summary)
        {
            // The editor's toast sits behind the sheet, so surface the export
            // summary there once the user closes it.
            pendingExportToast = summary;
        };
        exportPanel->onClosed = [this]
        {
            exportButton.grabKeyboardFocus();
            if (pendingExportToast.isNotEmpty())
            {
                showToast (pendingExportToast);
                pendingExportToast.clear();
            }
            refresh();
            owner.repaint();
        };
        owner.addAndMakeVisible (*exportPanel);
        exportPanel->setVisible (false);
        laidOutGroupId = activeGroupId;
        layout (owner.getLocalBounds());
        refresh();
    }

    void layout (juce::Rectangle<int> bounds)
    {
        const auto w = bounds.getWidth();
        const auto h = bounds.getHeight();
        margin = 12;
        constexpr int footerHeight = 50;
        const int contentTop = editorHeaderHeight + (ensembleMode ? ensembleBarHeight + 8 : 10);
        const int contentBottom = h - footerHeight - 10;
        clipRect = { margin, contentTop, w - 2 * margin, contentBottom - contentTop };
        actionRect = { 0, h - footerHeight, w, footerHeight };
        tracks.setBounds (clipRect);

        // Group tabs are the primary navigation and share the single header
        // row with the selected group's model tabs, which follow a chevron.
        // Ensemble is appended only when that group has more than one model
        // that can be blended together.
        const auto naturalGroupWidth = [] (const juce::Button& button)
        {
            return juce::jlimit (50, 148, static_cast<int> (button.getButtonText().length()) * 6 + 20);
        };
        int groupX = 188;
        for (const auto& tab : groupTabs)
        {
            const auto width = naturalGroupWidth (*tab);
            tab->setBounds (groupX, 9, width, 28);
            tab->setVisible (true);
            groupX += width + 2;
        }
        modelTabsStartX = groupTabs.empty() ? 188 : groupX + 12;

        // Model selector integrated into the header, like mode tabs in an
        // audio restoration processor rather than a library of web cards.
        // Size tabs from their labels and scale them together when the window
        // is narrow so the growing catalog within a group stays reachable.
        const auto naturalTabWidth = [] (const juce::Button& button)
        {
            return juce::jlimit (64, 164, static_cast<int> (button.getButtonText().length()) * 6 + 24);
        };
        std::vector<int> visibleModelIndexes;
        std::vector<int> tabWidths;
        int totalTabWidth = 0;
        const auto& models = ModelCatalog::all();
        for (size_t i = 0; i < modelTabs.size(); ++i)
        {
            const bool belongsToGroup = i < models.size() && models[i].groupId == activeGroupId;
            modelTabs[i]->setVisible (belongsToGroup);
            if (! belongsToGroup)
                continue;
            visibleModelIndexes.push_back (static_cast<int> (i));
            tabWidths.push_back (naturalTabWidth (*modelTabs[i]));
            totalTabWidth += tabWidths.back();
        }
        const bool showEnsembleTab = ModelCatalog::groupSupportsEnsemble (activeGroupId);
        ensembleTab.setVisible (showEnsembleTab);
        if (showEnsembleTab)
        {
            tabWidths.push_back (naturalTabWidth (ensembleTab));
            totalTabWidth += tabWidths.back();
        }
        const int availableTabWidth = juce::jmax (240, w - modelTabsStartX - 152);
        const int tabGaps = juce::jmax (0, static_cast<int> (tabWidths.size()) - 1) * 4;
        if (totalTabWidth + tabGaps > availableTabWidth)
        {
            const double scale = static_cast<double> (juce::jmax (1, availableTabWidth - tabGaps)) / static_cast<double> (totalTabWidth);
            for (auto& width : tabWidths)
                width = juce::jmax (40, static_cast<int> (std::floor (static_cast<double> (width) * scale)));
        }
        int tabX = modelTabsStartX;
        size_t widthIndex = 0;
        for (const auto index : visibleModelIndexes)
        {
            modelTabs[static_cast<size_t> (index)]->setBounds (tabX, 9, tabWidths[widthIndex], 28);
            tabX += tabWidths[widthIndex] + 4;
            ++widthIndex;
        }
        if (showEnsembleTab)
            ensembleTab.setBounds (tabX, 9, tabWidths[widthIndex], 28);

        if (ensembleMode)
        {
            const auto barY = editorHeaderHeight;
            const auto selectorWidth = [&] (const juce::Button& button)
            {
                return juce::jlimit (132, 196, static_cast<int> (button.getButtonText().length()) * 7 + 46);
            };
            int x = 16;
            const auto widthA = selectorWidth (selectorA);
            selectorA.setBounds (x, barY + 8, widthA, 26);
            x += widthA + 24;
            const auto widthB = selectorWidth (selectorB);
            selectorB.setBounds (x, barY + 8, widthB, 26);
            x += widthB;

            constexpr int mixLabelWidth = 32;
            constexpr int readoutWidth = ensembleReadoutWidth;
            const auto readoutX = w - 16 - readoutWidth;
            const auto sliderX = x + 18 + mixLabelWidth + 8;
            const auto sliderWidth = juce::jmax (80, readoutX - 14 - sliderX);
            mixSlider.setBounds (sliderX, barY + 9, sliderWidth, 24);
        }

        constexpr int primaryWidth = 132;
        constexpr int exportWidth = 106;
        constexpr int sourcesWidth = 72;
        primaryButton.setBounds (w - 14 - primaryWidth, actionRect.getY() + 10, primaryWidth, 30);
        exportButton.setBounds (primaryButton.getX() - 8 - exportWidth, actionRect.getY() + 10, exportWidth, 30);
        sourcesButton.setBounds (exportButton.getX() - 8 - sourcesWidth, actionRect.getY() + 10, sourcesWidth, 30);
        if (sourcesPanel != nullptr)
            sourcesPanel->setBounds (bounds);
        if (exportPanel != nullptr)
            exportPanel->setBounds (bounds);
    }

    void tick()
    {
        refresh();
    }

    void refresh()
    {
        const auto session = backend.getSession();
        if (session == nullptr)
            return;
        standaloneMode = backend.isStandaloneDesktop();
        araBound = backend.isAraBound() || standaloneMode;
        lastStatus = session->getStatus();
        lastClip = session->getClipInfo();
        selectedModelId = session->getSelectedModelId();
        ensembleMode = session->isEnsembleSelected();
        const auto ensembleSettings = session->getEnsembleSettings();

        // The active group follows the current selection so restored projects
        // reopen on the right tab and clicking a model keeps its group active.
        juce::String nextGroupId;
        if (ensembleMode)
        {
            if (const auto* info = ModelCatalog::find (ensembleSettings.modelAId))
                nextGroupId = info->groupId;
        }
        if (nextGroupId.isEmpty())
        {
            if (const auto* info = ModelCatalog::find (selectedModelId))
                nextGroupId = info->groupId;
        }
        if (ModelCatalog::findGroup (nextGroupId) == nullptr && ! ModelCatalog::groups().empty())
            nextGroupId = ModelCatalog::groups().front().id;
        activeGroupId = nextGroupId;
        if (ensembleMode != ensembleLaidOut || activeGroupId != laidOutGroupId)
        {
            ensembleLaidOut = ensembleMode;
            laidOutGroupId = activeGroupId;
            layout (owner.getLocalBounds());
        }
        const auto& groups = ModelCatalog::groups();
        for (size_t i = 0; i < groupTabs.size() && i < groups.size(); ++i)
            groupTabs[i]->setSelected (groups[i].id == activeGroupId);
        const auto views = session->getModelViews();
        for (size_t i = 0; i < modelTabs.size() && i < views.size(); ++i)
            modelTabs[i]->update (views[i], ! ensembleMode && views[i].info.id == selectedModelId);
        backendReady = BackendSettings{}.isRuntimeInstalled();

        const ModelView* selected = nullptr;
        const ModelView* viewA = nullptr;
        const ModelView* viewB = nullptr;
        for (const auto& view : views)
        {
            if (view.info.id == selectedModelId)
                selected = &view;
            if (view.info.id == ensembleSettings.modelAId)
                viewA = &view;
            if (view.info.id == ensembleSettings.modelBId)
                viewB = &view;
        }
        updateModelFeedback (selected, viewA, viewB);

        bool busy = lastStatus.isBusy();
        const bool ensembleReady = viewA != nullptr && viewB != nullptr && viewA->installed && viewB->installed;
        const auto isInstalling = [] (const ModelView* view)
        {
            return view != nullptr && (view->downloading || view->verifying || view->preparing);
        };
        const bool ensembleInstalling = isInstalling (viewA) || isInstalling (viewB);
        auto ensembleInstallProgress = 0.0f;
        if (ensembleInstalling)
        {
            auto activeCount = 0;
            auto total = 0.0f;
            for (const auto* view : { viewA, viewB })
            {
                if (! isInstalling (view))
                    continue;
                ++activeCount;
                if (view->downloading || view->preparing)
                    total += static_cast<float> (juce::jlimit (0.0, 1.0, view->progress));
                else if (view->verifying)
                    total += 0.5f;
            }
            if (activeCount > 0)
                ensembleInstallProgress = total / static_cast<float> (activeCount);
        }
        ensembleTab.update (ensembleMode, ensembleReady, ensembleInstalling, ensembleInstallProgress);

        selectorA.setButtonText ("A  " + (viewA != nullptr ? viewA->info.name : ensembleSettings.modelAId));
        selectorB.setButtonText ("B  " + (viewB != nullptr ? viewB->info.name : ensembleSettings.modelBId));
        selectorA.setEnabled (! busy);
        selectorB.setEnabled (! busy);
        selectorA.setVisible (ensembleMode);
        selectorB.setVisible (ensembleMode);
        mixSlider.setVisible (ensembleMode);
        mixSlider.setEnabled (ensembleMode);
        mixSlider.setMix (ensembleSettings.mixAmount);

        const auto cache = session->getRenderCache();
        hasResults = cache != nullptr;
        sourceOverview = session->getSourceWaveform();
        partialOverview = session->getPartialWaveform();
        finalOverview = session->getFinalWaveform();
        resultModelName = cache != nullptr ? cache->modelName : juce::String();
        // One pure state machine describes the loaded result against the
        // selected target: applied/pending pair and mix, missing cached parts,
        // auto-reblend eligibility and whether a failed re-blend needs a full
        // separation to recover. The readout, footer, primary button and
        // export annotations all read this same snapshot.
        noteReblendOutcome (lastStatus, cache, ensembleSettings);
        ensembleState = ensembleMode ? currentEnsembleState (cache, ensembleSettings, busy, backendReady)
                                     : EnsembleBlendState{};
        const auto nowMs = juce::Time::getMillisecondCounterHiRes();
        // The ARA playback renderer publishes the transport position lock-free.
        // A changing sequence means the host is still feeding render calls.
        // REAPER only calls that renderer while the clip is in range, so for
        // stopped/parked/out-of-range positions also poll the host playhead
        // that VST3 provides to this instance's backend.
        const auto cursor = session->getPlaybackCursor();
        if (playheadSession != session.get())
        {
            playheadSession = session.get();
            playheadSequence = cursor.sequence;
            playheadLastUpdateMs = 0.0;
        }
        if (cursor.sequence != playheadSequence)
        {
            playheadSequence = cursor.sequence;
            playheadLastUpdateMs = nowMs;
        }
        const bool transportFresh = cursor.sequence != 0 && playheadLastUpdateMs > 0.0
                                    && nowMs - playheadLastUpdateMs <= 350.0;
        playheadFraction = transportFresh && cursor.valid ? cursor.clipFraction : -1.0f;
        playheadPlaying = transportFresh && cursor.playing;
        playheadReported = transportFresh;
        const auto polledCursor = backend.pollTransportCursor();
        if (polledCursor.available)
        {
            playheadFraction = polledCursor.valid ? polledCursor.clipFraction : -1.0f;
            playheadPlaying = polledCursor.playing;
            playheadReported = true;
        }

        // Once the user settles on a new mix for an already-rendered ensemble,
        // re-blend the retained model results automatically. This is a local
        // additive mix, not a Metal render. The pure state only marks it
        // eligible while the loaded pair matches, cached parts are usable, the
        // backend is ready, no job is running and no attempt has been spent on
        // this exact target (so failure/cancel never retries in a loop).
        // Automatic re-blends are deferred while the Export sheet is open so
        // its "exports use the loaded result" notice stays true.
        const bool exportSheetOpen = exportPanel != nullptr && exportPanel->isVisible();
        if (ensembleMode && ensembleState.autoReblendEligible && ! exportSheetOpen
            && ! lastClip.timeStretched && cache != nullptr)
        {
            if (lastMixChangeMs <= 0.0 || nowMs - lastMixChangeMs >= 320.0)
            {
                const auto key = reblendKeyFor (cache, ensembleSettings);
                if (key != autoReblendAttemptKey)
                {
                    autoReblendAttemptKey = key;
                    if (backend.startEnsembleReblend())
                    {
                        lastReblendAttemptKey = key;
                        lastReblendJobId = session->getStatus().jobId;
                        failedReblendKey.clear();
                        lastStatus = session->getStatus();
                        busy = lastStatus.isBusy();
                        ensembleState = currentEnsembleState (cache, ensembleSettings, busy, backendReady);
                    }
                    else
                    {
                        autoReblendAttemptKey.clear();
                    }
                }
            }
        }

        juce::String primaryText = "Separate clip";
        PillButton::Style primaryStyle = PillButton::Style::Primary;
        bool primaryEnabled = true;
        if (busy)
        {
            if (lastStatus.cancelable)
            {
                primaryText = "Cancel";
                primaryStyle = PillButton::Style::Danger;
            }
            else
            {
                primaryText = "Finalizing...";
                primaryEnabled = false;
                primaryStyle = PillButton::Style::Secondary;
            }
        }
        else if (lastClip.valid && lastClip.timeStretched)
        {
            // Neither decoded stems nor Original monitoring can follow a host
            // time-stretch. Fail closed with a disabled explanation instead of
            // starting a job or allowing apparently healthy silent playback.
            primaryText = "Unsupported stretch";
            primaryEnabled = false;
            primaryStyle = PillButton::Style::Secondary;
        }
        else if (ensembleMode)
        {
            const bool downloadingA = viewA != nullptr && viewA->downloading;
            const bool downloadingB = viewB != nullptr && viewB->downloading;
            const bool verifyingA = viewA != nullptr && viewA->verifying;
            const bool verifyingB = viewB != nullptr && viewB->verifying;
            const bool preparingA = viewA != nullptr && viewA->preparing;
            const bool preparingB = viewB != nullptr && viewB->preparing;
            const bool missingA = viewA == nullptr || ! viewA->installed;
            const bool missingB = viewB == nullptr || ! viewB->installed;
            if (downloadingA || downloadingB)
            {
                primaryText = "Cancel download";
                primaryStyle = PillButton::Style::Danger;
            }
            else if (verifyingA || verifyingB)
            {
                primaryText = "Verifying models";
                primaryEnabled = false;
            }
            else if (preparingA || preparingB)
            {
                primaryText = "Preparing native weights";
                primaryEnabled = false;
            }
            else if (missingA || missingB)
            {
                if (missingA && missingB)
                {
                    primaryText = "Download models";
                }
                else
                {
                    const auto* missingView = missingA ? viewA : viewB;
                    if (missingView == nullptr)
                    {
                        primaryText = "Download models";
                    }
                    else
                    {
                        const auto failed = missingView->message.isNotEmpty() && ! missingView->message.containsIgnoreCase ("cancelled");
                        const auto preparationFailed = failed && (missingView->message.containsIgnoreCase ("prepare") || missingView->message.containsIgnoreCase ("converter"));
                        primaryText = failed ? (preparationFailed ? "Retry preparation" : "Retry download")
                                             : "Download " + missingView->info.name;
                    }
                }
            }
            else if (! backendReady)
            {
                primaryText = "Backend missing";
                primaryEnabled = false;
                primaryStyle = PillButton::Style::Secondary;
            }
            else if (standaloneMode && ! lastClip.valid)
            {
                primaryText = "Open audio file";
            }
            else if (! araBound)
            {
                primaryText = "ARA host required";
                primaryEnabled = false;
            }
            else if (! lastClip.valid)
            {
                primaryText = lastClip.isMultipleSources() ? "One clip per instance" : "Waiting for ARA clip";
                primaryEnabled = false;
            }
            else if (ensembleState.canApplyMix)
            {
                // A local mix-only re-blend can apply the target. This is the
                // normal "Apply mix" state while the debounce/auto path runs.
                primaryText = "Apply mix";
            }
            else if (ensembleState.pending)
            {
                // The target cannot be applied by a cached re-blend: the pair
                // changed, the retained parts are missing, the loaded result
                // is not an ensemble, or a re-blend just failed. A full
                // separation is the truthful recovery and applies the target.
                primaryText = "Separate clip";
            }
            else
            {
                const bool samePair = cache != nullptr && cache->isEnsemble
                                      && cache->ensembleModelAId == ensembleSettings.modelAId
                                      && cache->ensembleModelBId == ensembleSettings.modelBId;
                const bool sameResult = hasResults && lastStatus.phase == Phase::Complete && samePair;
                primaryText = sameResult ? "Separate again" : "Separate clip";
            }
        }
        else if (selected == nullptr)
        {
            primaryText = "Choose a model";
            primaryEnabled = false;
        }
        else if (selected->downloading)
        {
            primaryText = "Cancel download";
            primaryStyle = PillButton::Style::Danger;
        }
        else if (selected->verifying)
        {
            primaryText = "Verifying model";
            primaryEnabled = false;
        }
        else if (selected->preparing)
        {
            primaryText = "Preparing native weights";
            primaryEnabled = false;
        }
        else if (! selected->installed)
        {
            const auto failed = selected->message.isNotEmpty() && ! selected->message.containsIgnoreCase ("cancelled");
            const auto preparationFailed = failed && (selected->message.containsIgnoreCase ("prepare") || selected->message.containsIgnoreCase ("converter"));
            primaryText = failed ? (preparationFailed ? "Retry preparation" : "Retry download") : "Download model";
        }
        else
        {
            const bool sameResult = hasResults && lastStatus.phase == Phase::Complete && lastStatus.modelId == selectedModelId;
            if (! backendReady)
            {
                primaryText = "Backend missing";
                primaryEnabled = false;
                primaryStyle = PillButton::Style::Secondary;
            }
            else if (standaloneMode && ! lastClip.valid)
            {
                primaryText = "Open audio file";
            }
            else if (! araBound)
            {
                primaryText = "ARA host required";
                primaryEnabled = false;
            }
            else if (! lastClip.valid)
            {
                primaryText = lastClip.isMultipleSources() ? "One clip per instance" : "Waiting for ARA clip";
                primaryEnabled = false;
            }
            else
            {
                primaryText = sameResult ? "Separate again" : "Separate clip";
            }
        }
        primaryButton.setStyle (primaryStyle);
        primaryButton.setButtonLabel (primaryText);
        primaryButton.setEnabled (primaryEnabled);
        exportButton.setEnabled (hasResults && ! busy && ! lastClip.timeStretched);
        // A pending ensemble target never changes what Export writes: the
        // loaded result is the source. Annotate the button (label + tooltip)
        // and refresh the open sheet's notice from the same state snapshot.
        exportButton.setButtonLabel (ensembleState.pending ? "Export loaded" : "Export WAVs");
        exportButton.setTooltip (lastClip.timeStretched
                                     ? "Time-stretched clips are unsupported. Set the item playrate to 1.0 to export."
                                     : (ensembleState.pending
                                            ? "Export the loaded result: " + appliedResultDescription()
                                                  + ". Pending target " + formatEnsembleSplit (ensembleState.targetMix)
                                                  + " is not applied."
                                            : "Export stems and custom mixes from the loaded result"));
        if (exportPanel != nullptr && exportPanel->isVisible())
            exportPanel->refreshResultNotice();
        updateTrackView (cache, busy);
        tracks.refresh();
        tracks.repaint();
    }

    /** Keeps the footer informative while a model download, verification,
        conversion or compatibility rejection is the active model action.
    */
    void updateModelFeedback (const ModelView* selected, const ModelView* viewA, const ModelView* viewB)
    {
        modelFeedbackActive = false;
        modelFeedbackIsError = false;
        modelFeedbackProgress = 0.0f;
        modelFeedbackTitle.clear();
        modelFeedbackDetail.clear();

        const auto consider = [this] (const ModelView* view) -> bool
        {
            if (view == nullptr || view->installed)
                return false;
            if (view->downloading)
            {
                modelFeedbackActive = true;
                modelFeedbackIsError = false;
                modelFeedbackTitle = "Downloading " + view->info.name;
                modelFeedbackDetail = view->customSource ? juce::String ("Custom source") : juce::String ("Publisher source");
                const auto host = juce::URL (view->sourceUrl).getDomain();
                if (host.isNotEmpty())
                    modelFeedbackDetail += "  /  " + host;
                modelFeedbackDetail += "  /  Size and SHA-256 verified before install";
                modelFeedbackProgress = juce::jlimit (0.0f, 1.0f, static_cast<float> (view->progress));
                return true;
            }
            if (view->verifying)
            {
                modelFeedbackActive = true;
                modelFeedbackIsError = false;
                modelFeedbackTitle = "Verifying " + view->info.name;
                modelFeedbackDetail = "Checking pinned size and SHA-256 compatibility";
                modelFeedbackProgress = 0.5f;
                return true;
            }
            if (view->preparing)
            {
                modelFeedbackActive = true;
                modelFeedbackIsError = false;
                modelFeedbackTitle = view->message.isNotEmpty() ? view->message : juce::String ("Preparing native weights");
                modelFeedbackDetail = view->info.name + "  /  Converting verified weights for Metal inference";
                modelFeedbackProgress = juce::jlimit (0.0f, 1.0f, static_cast<float> (view->progress));
                return true;
            }
            if (view->message.isNotEmpty() && ! view->message.containsIgnoreCase ("cancelled"))
            {
                modelFeedbackActive = true;
                modelFeedbackIsError = true;
                modelFeedbackTitle = view->info.name + " could not be installed";
                modelFeedbackDetail = view->message;
                modelFeedbackProgress = 0.0f;
                return true;
            }
            return false;
        };

        if (ensembleMode)
        {
            if (consider (viewA))
                return;
            consider (viewB);
            return;
        }
        consider (selected);
    }

    void updateTrackView (const std::shared_ptr<const RenderCache>& cache, bool working)
    {
        juce::String title, detail;
        if (standaloneMode && ! lastClip.valid)
        {
            title = "No audio file loaded";
            detail = "Open an audio file or drop one on this window to begin.";
        }
        else if (! araBound)
        {
            title = "No ARA audio source";
            detail = "Insert Stemline on an audio item in an ARA host such as REAPER.";
        }
        else if (lastClip.isMultipleSources())
        {
            title = "Multiple sources detected";
            detail = juce::String (lastClip.sourceCount) + " audio sources are visible. Use one clip per Stemline instance.";
        }
        else if (! lastClip.valid)
        {
            title = standaloneMode ? "No audio file loaded" : "Waiting for clip";
            detail = standaloneMode ? "Open an audio file or drop one on this window to begin."
                                    : "The ARA host has not assigned an audio source yet.";
        }
        else
        {
            title = lastClip.name.isNotEmpty() ? lastClip.name : "Untitled clip";
            detail = juce::String (lastClip.numChannels == 1 ? "Mono" : "Stereo") + "  /  "
                   + juce::String (lastClip.sampleRate / 1000.0, 1) + " kHz  /  "
                   + formatDuration (lastClip.durationSeconds) + "  /  Render "
                   + (lastClip.renderSampleRate > 0.0 ? juce::String (lastClip.renderSampleRate / 1000.0, 1) + " kHz" : juce::String ("rate pending"));
            if (lastClip.timeStretched)
                detail += juce::String::fromUTF8 ("  /  Time-stretch \xC3\x97") + juce::String (lastClip.timeStretchRatio, 3);
        }

        juce::String stateText;
        juce::Colour stateColour = textSecondary;
        if (lastClip.valid && lastClip.timeStretched)
        {
            stateColour = errorRed;
            stateText = "Stretch unsupported";
        }
        else if (working && lastStatus.ensemble)
        {
            stateColour = coral;
            const auto overallPercent = juce::roundToInt (juce::jlimit (0.0f, 1.0f, lastStatus.progress) * 100.0f);
            if (lastStatus.stage == "blending")
                stateText = "Re-blending mix";
            else if (lastStatus.stage == "finalizing" || lastStatus.stage == "loading_results")
                stateText = finalOverview != nullptr && cache != nullptr ? "Finalizing ensemble" : "Finalizing stems";
            else if (overallPercent > 0)
                stateText = "Ensembling  /  " + juce::String (overallPercent) + "%";
            else
                stateText = "Ensembling on Metal";
        }
        else if (working && sourceOverview != nullptr)
        {
            stateColour = coral;
            const auto actualPercent = juce::roundToInt (juce::jlimit (0.0f, 1.0f, (lastStatus.progress - 0.12f) / 0.80f) * 100.0f);
            if (lastStatus.stage == "postprocessing" || lastStatus.stage == "finalizing" || lastStatus.stage == "loading_results")
                stateText = "Finalizing stems";
            else if (lastStatus.stage == "separating" && actualPercent > 0)
                stateText = "Separating  /  " + juce::String (actualPercent) + "%";
            else if (lastStatus.stage == "separating")
                stateText = "Separating on Metal";
            else if (lastStatus.stage == "preparing")
                stateText = "Preparing clip";
            else if (lastStatus.stage == "starting")
                stateText = "Starting Metal";
            else if (lastStatus.stage == "loading_audio")
                stateText = "Reading clip";
            else if (lastStatus.stage == "loading_model")
                stateText = "Loading model";
            else
                stateText = "Extracting stems";
        }
        else if (working)
        {
            stateColour = amber;
            stateText = finalOverview != nullptr ? "Starting new render..." : "Preparing waveforms...";
        }
        else if (lastStatus.phase == Phase::Failed)
        {
            stateColour = errorRed;
            stateText = "Last run failed";
        }
        else if (lastStatus.phase == Phase::Cancelled)
        {
            stateColour = amber;
            stateText = "Cancelled";
        }
        else if (finalOverview != nullptr && cache != nullptr)
        {
            const auto stemCount = juce::jmax (0, static_cast<int> (finalOverview->lanes.size()) - 1);
            const auto modelText = resultModelName.isNotEmpty() ? resultModelName : juce::String ("Stems");
            if (ensembleState.pending)
            {
                // The loaded result is still the one playing and exportable;
                // name it as loaded while the target pair/mix is pending.
                stateColour = amber;
                stateText = "Loaded result: " + modelText + "  /  "
                          + juce::String (stemCount) + (stemCount == 1 ? " stem" : " stems");
            }
            else
            {
                stateColour = mint;
                stateText = modelText + "  /  "
                          + juce::String (stemCount) + (stemCount == 1 ? " stem" : " stems");
            }
        }
        else
        {
            stateText = araBound && lastClip.valid ? "Ready to separate"
                                                   : (standaloneMode ? "Open an audio file" : "Not connected");
        }

        auto& state = tracks.view;
        state.title = title;
        state.detail = detail;
        state.stateText = stateText;
        state.stateColour = stateColour;
        state.sourceOverview = sourceOverview;
        state.partialOverview = partialOverview;
        state.finalOverview = finalOverview;
        state.durationSeconds = lastClip.durationSeconds > 0.0 ? lastClip.durationSeconds : 0.0;
        // The progression/scan front is exactly the coverage of the partial
        // envelopes in the stem lanes. It advances when chunks land (or resets
        // when an ensemble starts its second model's fresh partial sequence),
        // never on an elapsed-time sweep ahead of the delivered predictions.
        state.reveal = livePartialCoverageFraction (partialOverview.get());
        // While a previous result exists it stays live in the unified surface,
        // controls included, until the new cache is published. A first render
        // has no cache yet, so its source lane shows the original clip waveform
        // immediately and the incoming model's stems preview live over it.
        state.sourceVisible = cache == nullptr && sourceOverview != nullptr;
        state.liveView = working && state.sourceVisible;
        state.finalView = cache != nullptr && finalOverview != nullptr;
        state.busy = working;
        state.araBound = araBound;
        state.standalone = standaloneMode;
        state.clipValid = lastClip.valid;
        state.hostPlayheadFraction = playheadFraction;
        state.hostPlayheadPlaying = playheadPlaying;
        state.hostCursorReported = playheadReported;
    }

    void selectModel (int index)
    {
        const auto& models = ModelCatalog::all();
        if (! juce::isPositiveAndBelow (index, static_cast<int> (models.size())))
            return;
        const auto session = backend.getSession();
        if (session == nullptr)
            return;
        const auto& info = models[static_cast<size_t> (index)];
        if (session->isEnsembleSelected())
            session->setEnsembleSelected (false);
        if (session->getSelectedModelId() != info.id)
            session->setSelectedModelId (info.id);
        activeGroupId = info.groupId;
        lastModelByGroup[info.groupId] = info.id;
        refresh();
        owner.repaint();
    }

    /** Switches to another model group and selects that group's most recent
        model, falling back to its recommended or first model.
    */
    void selectGroup (const juce::String& groupId)
    {
        const auto session = backend.getSession();
        if (session == nullptr || ModelCatalog::findGroup (groupId) == nullptr)
            return;
        if (activeGroupId == groupId)
            return;

        const auto currentId = session->getSelectedModelId();
        if (const auto* current = ModelCatalog::find (currentId); current != nullptr && current->groupId == activeGroupId)
            lastModelByGroup[activeGroupId] = currentId;

        juce::String targetId;
        if (const auto found = lastModelByGroup.find (groupId); found != lastModelByGroup.end())
            targetId = found->second;
        const auto* remembered = ModelCatalog::find (targetId);
        if (remembered == nullptr || remembered->groupId != groupId)
        {
            const auto members = ModelCatalog::modelsInGroup (groupId);
            if (members.empty())
                return;
            targetId = members.front()->id;
            for (const auto* member : members)
            {
                if (member->recommended)
                {
                    targetId = member->id;
                    break;
                }
            }
        }

        if (session->isEnsembleSelected())
            session->setEnsembleSelected (false);
        if (session->getSelectedModelId() != targetId)
            session->setSelectedModelId (targetId);
        activeGroupId = groupId;
        lastModelByGroup[groupId] = targetId;
        refresh();
        owner.repaint();
    }

    void selectEnsemble()
    {
        const auto session = backend.getSession();
        if (session == nullptr || ! ModelCatalog::groupSupportsEnsemble (activeGroupId))
            return;
        if (! session->isEnsembleSelected())
        {
            const auto currentId = session->getSelectedModelId();
            if (const auto* info = ModelCatalog::find (currentId))
                lastModelByGroup[info->groupId] = currentId;
        }
        const auto settings = session->getEnsembleSettings();
        const auto* modelA = ModelCatalog::find (settings.modelAId);
        if (modelA == nullptr || modelA->groupId != activeGroupId)
            return;
        session->setEnsembleSelected (true);
        resetEnsembleAttemptState();
        lastMixChangeMs = 0.0;
        refresh();
        owner.repaint();
    }

    void ensembleMixChanged (float mix)
    {
        const auto session = backend.getSession();
        if (session == nullptr)
            return;
        session->setEnsembleMix (mix);
        lastMixChangeMs = juce::Time::getMillisecondCounterHiRes();
        // A new target mix is a new attempt: clear the spent/failure keys so
        // the normal automatic re-blend policy applies again when it is safe.
        resetEnsembleAttemptState();
    }

    void modelAction (int index)
    {
        const auto& models = ModelCatalog::all();
        if (! juce::isPositiveAndBelow (index, static_cast<int> (models.size())))
            return;
        const auto& info = models[static_cast<size_t> (index)];
        const auto session = backend.getSession();
        const auto views = session->getModelViews();
        for (const auto& view : views)
        {
            if (view.info.id != info.id)
                continue;
            if (view.downloading)
            {
                session->cancelModelDownload (info.id);
            }
            else if (view.verifying || view.preparing)
            {
                return;
            }
            else if (! view.installed)
            {
                session->setSelectedModelId (info.id);
                session->downloadModel (info.id);
            }
            else
            {
                session->setSelectedModelId (info.id);
            }
            break;
        }
        refresh();
        owner.repaint();
    }

    void primaryAction()
    {
        const auto session = backend.getSession();
        const auto status = session->getStatus();
        if (status.isBusy())
        {
            backend.cancelSeparation();
            return;
        }
        const auto views = session->getModelViews();
        if (session->isEnsembleSelected())
        {
            const auto ensemble = session->getEnsembleSettings();
            const ModelView* viewA = nullptr;
            const ModelView* viewB = nullptr;
            for (const auto& view : views)
            {
                if (view.info.id == ensemble.modelAId)
                    viewA = &view;
                if (view.info.id == ensemble.modelBId)
                    viewB = &view;
            }
            bool cancelledAny = false;
            bool waitingForPreparation = false;
            for (const auto* view : { viewA, viewB })
            {
                if (view == nullptr)
                    continue;
                if (view->downloading)
                {
                    session->cancelModelDownload (view->info.id);
                    cancelledAny = true;
                }
                else if (view->verifying || view->preparing)
                {
                    waitingForPreparation = true;
                }
            }
            if (cancelledAny || waitingForPreparation)
            {
                refresh();
                owner.repaint();
                return;
            }

            bool startedDownload = false;
            for (const auto* view : { viewA, viewB })
            {
                if (view != nullptr && ! view->installed && ! view->downloading && ! view->verifying && ! view->preparing)
                {
                    session->downloadModel (view->info.id);
                    startedDownload = true;
                }
            }
            if (startedDownload)
            {
                refresh();
                owner.repaint();
                return;
            }
            if (standaloneMode && ! session->getClipInfo().valid)
            {
                backend.requestOpenAudioFile();
                return;
            }

            // Re-evaluate the target against the current scene at click time so
            // a just-changed pair/mix cannot start the wrong action from a
            // stale animation tick.
            const auto cache = session->getRenderCache();
            noteReblendOutcome (status, cache, ensemble);
            const auto liveState = currentEnsembleState (cache, ensemble, status.isBusy(), backendReady);
            if (liveState.canApplyMix)
            {
                const auto key = reblendKeyFor (cache, ensemble);
                if (backend.startEnsembleReblend())
                {
                    autoReblendAttemptKey = key;
                    lastReblendAttemptKey = key;
                    lastReblendJobId = session->getStatus().jobId;
                    failedReblendKey.clear();
                }
                refresh();
                owner.repaint();
                return;
            }
            // The target can only be applied by a full separation: the pair
            // changed, cached parts are missing, the loaded result is not an
            // ensemble, or a local re-blend failed and this is its recovery.
            // (A no-op "Separate again" when the target is already applied also
            // takes this path.)
            autoReblendAttemptKey.clear();
            backend.startSeparation();
            refresh();
            owner.repaint();
            return;
        }
        const auto selectedId = session->getSelectedModelId();
        for (const auto& view : views)
        {
            if (view.info.id != selectedId)
                continue;
            if (view.downloading)
            {
                session->cancelModelDownload (selectedId);
                return;
            }
            if (view.verifying || view.preparing)
                return;
            if (! view.installed)
            {
                session->downloadModel (selectedId);
                return;
            }
            break;
        }
        if (standaloneMode && ! session->getClipInfo().valid)
        {
            backend.requestOpenAudioFile();
            return;
        }
        backend.startSeparation();
        refresh();
        owner.repaint();
    }

    void openExport()
    {
        const auto session = backend.getSession();
        const auto cache = session->getRenderCache();
        if (cache == nullptr || exportPanel == nullptr || session->getStatus().isBusy() || backend.isJobRunning())
            return;
        if (session->getClipInfo().timeStretched)
            return;
        exportPanel->setBounds (owner.getLocalBounds());
        exportPanel->open();
        owner.repaint();
    }

    void showToast (const juce::String& message, bool isError = false)
    {
        toastMessage = message;
        toastIsError = isError;
        toastExpiryMs = juce::Time::getMillisecondCounterHiRes() + 6500.0;
        owner.repaint();
    }

    void openSources()
    {
        if (sourcesPanel == nullptr)
            return;
        sourcesPanel->setBounds (owner.getLocalBounds());
        sourcesPanel->open();
        owner.repaint();
    }

    void paint (juce::Graphics& g, juce::Rectangle<int> bounds)
    {
        // Flat graphite work surface. The only colour accents are signal
        // colours and one cool blue used for selection/activity.
        g.setGradientFill (juce::ColourGradient (bgTop, 0.0f, 0.0f, bgDeep, 0.0f, static_cast<float> (bounds.getHeight()), false));
        g.fillRect (bounds);
        drawHeader (g, bounds);
        if (ensembleMode)
            drawEnsembleBar (g);
        drawActionBar (g);
        drawToast (g);
    }

private:
    /** Stable identity of one loaded result + selected target. Used only as an
        in-session bookkeeping key for automatic re-blend attempts, retries and
        the failure that routes recovery to a full separation.
    */
    juce::String reblendKeyFor (const std::shared_ptr<const RenderCache>& cache, const EnsembleSettings& settings) const
    {
        if (cache == nullptr)
            return {};
        return cache->jobDir + "|" + settings.modelAId + "|" + settings.modelBId + "|"
               + juce::String (static_cast<double> (clampEnsembleMix (settings.mixAmount)), 4);
    }

    /** Records a failed re-blend against the loaded result + target it tried to
        apply. Only the job this editor launched as a local re-blend can mark
        that target failed; a full-separation failure or an older target does
        not leak into the state.
    */
    void noteReblendOutcome (const JobStatus& status,
                             const std::shared_ptr<const RenderCache>& cache,
                             const EnsembleSettings& settings)
    {
        if (status.phase != Phase::Failed || cache == nullptr || lastReblendJobId.isEmpty())
            return;
        if (status.jobId != lastReblendJobId || lastReblendAttemptKey.isEmpty())
            return;
        const auto targetKey = reblendKeyFor (cache, settings);
        if (lastReblendAttemptKey == targetKey)
            failedReblendKey = targetKey;
    }

    EnsembleBlendState currentEnsembleState (const std::shared_ptr<const RenderCache>& cache,
                                             const EnsembleSettings& settings,
                                             bool busyNow,
                                             bool backendReadyNow) const
    {
        const auto targetKey = reblendKeyFor (cache, settings);
        EnsembleBlendContext context;
        context.ensembleSelected = true;
        context.backendReady = backendReadyNow;
        context.busy = busyNow;
        context.autoAttemptSpent = autoReblendAttemptKey.isNotEmpty() && autoReblendAttemptKey == targetKey;
        context.lastAttemptFailed = failedReblendKey.isNotEmpty() && failedReblendKey == targetKey;
        context.targetModelAId = settings.modelAId;
        context.targetModelBId = settings.modelBId;
        context.targetMix = settings.mixAmount;
        context.loadedResult = cache.get();
        return evaluateEnsembleBlendState (context);
    }

    /** Changing the target clears spent/failed attempt bookkeeping so the
        normal automatic re-blend policy applies again for the new target.
    */
    void resetEnsembleAttemptState()
    {
        autoReblendAttemptKey.clear();
        lastReblendAttemptKey.clear();
        lastReblendJobId.clear();
        failedReblendKey.clear();
    }

    /** Names the loaded result and, for an ensemble, its applied split. */
    juce::String appliedResultDescription() const
    {
        if (! ensembleState.hasLoadedResult)
            return "No result loaded";
        if (ensembleState.loadedIsEnsemble)
            return ensembleState.loadedModelName + "  /  " + formatEnsembleSplit (ensembleState.loadedMix);
        return ensembleState.loadedModelName;
    }

    /** "A + B" display names of the selected target pair, with id fallback. */
    juce::String targetEnsembleName() const
    {
        const auto* infoA = ModelCatalog::find (ensembleState.targetModelAId);
        const auto* infoB = ModelCatalog::find (ensembleState.targetModelBId);
        const auto nameA = infoA != nullptr ? infoA->name : ensembleState.targetModelAId;
        const auto nameB = infoB != nullptr ? infoB->name : ensembleState.targetModelBId;
        return nameA + " + " + nameB;
    }

    /** One short truthful line saying how the pending target can be applied. */
    juce::String pendingHint() const
    {
        if (! ensembleState.pending)
            return {};
        if (! backendReady)
            return "Metal backend is not installed";
        if (! araBound)
            return "Open an audio file first";
        if (! lastClip.valid)
            return lastClip.isMultipleSources() ? "Use one clip per instance"
                                                : (standaloneMode ? "Open an audio file first" : "Waiting for the ARA clip");
        if (ensembleState.reblendFailed)
            return "Use Separate clip to render both models again";
        if (ensembleState.canApplyMix)
            return ensembleState.autoReblendEligible ? "Applying the pending mix..." : "Apply mix to update";
        if (ensembleState.samePair && ! ensembleState.partsUsable)
            return "Cached model parts are missing; use Separate clip to render both models again";
        return "Separate clip to apply the pending target";
    }

    void drawEnsembleBar (juce::Graphics& g)
    {
        const auto w = static_cast<float> (actionRect.getWidth());
        const auto top = static_cast<float> (editorHeaderHeight);
        const auto bottom = top + static_cast<float> (ensembleBarHeight);
        g.setColour (juce::Colour (0xff181b1f));
        g.fillRect (0.0f, top, w, static_cast<float> (ensembleBarHeight));
        g.setColour (borderSoft);
        g.fillRect (0.0f, bottom - 1.0f, w, 1.0f);

        // Plus sign between the two model slots.
        const auto plusX = static_cast<float> (selectorA.getRight() + selectorB.getX()) * 0.5f;
        g.setColour (textSecondary.withAlpha (0.78f));
        g.setFont (uiFont (13.0f, false));
        g.drawText ("+", static_cast<int> (plusX) - 8, static_cast<int> (top), 16, ensembleBarHeight,
                    juce::Justification::centred, false);

        // Mix label immediately before the horizontal blend control.
        const auto mixLabelX = selectorB.getRight() + 18;
        g.setColour (textSecondary.withAlpha (0.62f));
        g.setFont (uiFont (8.4f, true));
        g.drawText ("MIX", mixLabelX, static_cast<int> (top), 32, ensembleBarHeight,
                    juce::Justification::centredLeft, false);

        // The readout never formats the slider target as if it were applied.
        // Row one names the loaded/applied result (or the target only when
        // nothing is rendered yet); row two appears only while a target is
        // pending. It uses the same monospace voice as the dB readouts.
        const auto readoutRight = static_cast<float> (actionRect.getWidth() - 16);
        const auto readoutLeft = readoutRight - static_cast<float> (ensembleReadoutWidth);
        const auto captionWidth = 46.0f;
        const auto valueX = readoutLeft + captionWidth + 6.0f;
        const auto valueWidth = readoutRight - valueX;
        const auto drawReadoutRow = [&] (float y, float height, const juce::String& caption, const juce::String& value,
                                         juce::Colour captionColour, juce::Colour valueColour)
        {
            g.setColour (captionColour);
            g.setFont (uiFont (7.6f, true));
            g.drawText (caption, juce::Rectangle<int> (juce::roundToInt (readoutLeft), juce::roundToInt (y),
                                                       juce::roundToInt (captionWidth), juce::roundToInt (height)),
                        juce::Justification::centredLeft, false);
            g.setColour (valueColour);
            g.setFont (monoFont (9.8f));
            g.drawFittedText (value, juce::Rectangle<int> (juce::roundToInt (valueX), juce::roundToInt (y),
                                                           juce::roundToInt (valueWidth), juce::roundToInt (height)),
                              juce::Justification::centredRight, 1, 0.72f);
        };

        const auto& state = ensembleState;
        const auto captionDim = textSecondary.withAlpha (0.62f);
        const auto valueBright = textPrimary.withAlpha (0.92f);
        juce::String appliedCaption;
        juce::String appliedValue;
        if (state.loadedIsEnsemble)
        {
            appliedCaption = "APPLIED";
            appliedValue = formatEnsembleSplit (state.loadedMix);
        }
        else if (state.hasLoadedResult)
        {
            appliedCaption = "LOADED";
            appliedValue = state.loadedModelName;
        }
        else
        {
            appliedCaption = "TARGET";
            appliedValue = formatEnsembleSplit (state.targetMix);
        }

        if (state.pending)
        {
            // Loaded result first, then the unapplied target it does not match.
            drawReadoutRow (top + 5.0f, 15.0f, appliedCaption, appliedValue, captionDim, valueBright);
            drawReadoutRow (top + 21.0f, 15.0f, "PENDING", formatEnsembleSplit (state.targetMix),
                            amber.withAlpha (0.90f), amber);
        }
        else if (! state.hasLoadedResult && state.ensembleMode)
        {
            drawReadoutRow (top + 5.0f, 15.0f, appliedCaption, appliedValue, captionDim, valueBright);
            g.setColour (textSecondary.withAlpha (0.74f));
            g.setFont (uiFont (8.4f, false));
            g.drawFittedText ("Not rendered yet",
                              juce::Rectangle<int> (juce::roundToInt (readoutLeft), juce::roundToInt (top + 21.0f),
                                                    juce::roundToInt (ensembleReadoutWidth), 14),
                              juce::Justification::centredRight, 1, 0.80f);
        }
        else
        {
            drawReadoutRow (top + 13.0f, 16.0f, appliedCaption, appliedValue, captionDim, valueBright);
        }
    }

    void showEnsembleMenu (bool forSlotA)
    {
        const auto session = backend.getSession();
        if (session == nullptr)
            return;
        const auto eligible = ModelCatalog::ensembleModelsInGroup (activeGroupId);
        if (eligible.empty())
            return;
        const auto settings = session->getEnsembleSettings();
        const auto currentId = forSlotA ? settings.modelAId : settings.modelBId;
        juce::PopupMenu menu;
        for (int i = 0; i < static_cast<int> (eligible.size()); ++i)
        {
            const auto* info = eligible[static_cast<size_t> (i)];
            menu.addItem (i + 1, info->name, true, info->id == currentId);
        }
        auto* target = forSlotA ? static_cast<juce::Component*> (&selectorA) : &selectorB;
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (target)
                                .withMinimumWidth (174).withStandardItemHeight (24),
                            [this, forSlotA] (int result)
                            {
                                if (result <= 0)
                                    return;
                                const auto models = ModelCatalog::ensembleModelsInGroup (activeGroupId);
                                const auto index = result - 1;
                                if (! juce::isPositiveAndBelow (index, static_cast<int> (models.size())))
                                    return;
                                chooseEnsembleModel (forSlotA, models[static_cast<size_t> (index)]->id);
                            });
    }

    void chooseEnsembleModel (bool forSlotA, const juce::String& modelId)
    {
        const auto session = backend.getSession();
        if (session == nullptr)
            return;
        auto settings = session->getEnsembleSettings();
        if (forSlotA)
        {
            if (modelId == settings.modelAId)
                return;
            if (modelId == settings.modelBId)
                settings.modelBId = settings.modelAId;
            settings.modelAId = modelId;
        }
        else
        {
            if (modelId == settings.modelBId)
                return;
            if (modelId == settings.modelAId)
                settings.modelAId = settings.modelBId;
            settings.modelBId = modelId;
        }
        session->setEnsembleSettings (settings);
        resetEnsembleAttemptState();
        lastMixChangeMs = 0.0;
        refresh();
        owner.repaint();
    }

    void drawHeader (juce::Graphics& g, juce::Rectangle<int> bounds)
    {
        const auto w = static_cast<float> (bounds.getWidth());
        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (0.0f, 0.0f, w, static_cast<float> (editorHeaderHeight));
        g.setColour (borderSoft);
        g.fillRect (0.0f, static_cast<float> (editorHeaderHeight - 1), w, 1.0f);

        // Compact waveform brand mark, drawn from primitives so no image
        // assets or splashy gradients are required.
        const juce::Rectangle<float> mark (14.0f, 10.0f, 26.0f, 26.0f);
        g.setColour (juce::Colour (0xff252b31));
        g.fillRoundedRectangle (mark, 4.0f);
        g.setColour (juce::Colour (0xff414b56));
        g.drawRoundedRectangle (mark.reduced (0.5f), 4.0f, 1.0f);
        const std::array<float, 5> bars { 7.0f, 13.0f, 18.0f, 10.0f, 5.0f };
        for (int i = 0; i < 5; ++i)
        {
            const auto bar = bars[static_cast<size_t> (i)];
            g.setColour ((i == 2 ? coral.brighter (0.12f) : coral.withAlpha (i == 0 || i == 4 ? 0.56f : 0.82f)));
            g.fillRoundedRectangle (20.5f + static_cast<float> (i) * 3.5f, 23.0f - bar * 0.5f, 2.2f, bar, 1.1f);
        }
        g.setColour (textPrimary);
        g.setFont (uiFont (15.4f, true));
        g.drawText ("Stemline", 49, 11, 78, 24, juce::Justification::centredLeft, false);
        g.setColour (textSecondary.withAlpha (0.8f));
        g.setFont (uiFont (8.0f, true));
        const auto tagText = standaloneMode ? juce::String ("DESKTOP") : juce::String ("ARA");
        const juce::Rectangle<float> araTag (124.0f, 15.0f, standaloneMode ? 47.0f : 27.0f, 15.0f);
        g.setColour (borderSoft);
        g.drawRoundedRectangle (araTag, 2.5f, 1.0f);
        g.setFont (uiFont (7.2f, true));
        g.drawText (tagText, araTag.toNearestInt(), juce::Justification::centred, false);
        g.setColour (borderSoft);
        g.fillRect (169.0f, 11.0f, 1.0f, 24.0f);

        // Small chevron between the parent group tabs and their nested model
        // tabs. It is painted by the header behind the transparent gap between
        // the two sets of child buttons.
        if (! groupTabs.empty() && modelTabsStartX > groupTabs.back()->getRight())
        {
            const auto chevronX = (static_cast<float> (groupTabs.back()->getRight())
                                   + static_cast<float> (modelTabsStartX)) * 0.5f - 2.0f;
            constexpr auto chevronY = 23.0f;
            juce::Path chevron;
            chevron.startNewSubPath (chevronX, chevronY - 3.2f);
            chevron.lineTo (chevronX + 4.2f, chevronY);
            chevron.lineTo (chevronX, chevronY + 3.2f);
            g.setColour (textSecondary.withAlpha (0.62f));
            g.strokePath (chevron, juce::PathStrokeType (1.35f, juce::PathStrokeType::curved,
                                                         juce::PathStrokeType::rounded));
        }

        // Engine status, like a small hardware-style LED rather than a chip.
        const bool busy = backendReady && lastStatus.isBusy();
        const auto stateText = backendReady ? (busy ? juce::String ("Metal / working") : juce::String ("Metal")) : juce::String ("Backend missing");
        const auto ledColour = backendReady ? (busy ? coral : mint) : errorRed;
        const int stateX = bounds.getWidth() - 16 - 124;
        const auto pulse = busy ? 0.72f + 0.28f * static_cast<float> (std::sin (juce::Time::getMillisecondCounterHiRes() * 0.006)) : 1.0f;
        g.setColour (ledColour.withAlpha (pulse));
        g.fillEllipse (static_cast<float> (stateX + 2), 21.0f, 6.0f, 6.0f);
        g.setColour (backendReady ? textSecondary : errorRed);
        g.setFont (uiFont (10.2f, false));
        g.drawText (stateText, stateX + 15, 13, 109, 22, juce::Justification::centredLeft, false);
    }

    void drawActionBar (juce::Graphics& g)
    {
        const auto footer = actionRect.toFloat();
        g.setColour (juce::Colour (0xff1b1e22));
        g.fillRect (footer);
        g.setColour (borderSoft);
        g.fillRect (footer.getX(), footer.getY(), footer.getWidth(), 1.0f);
        g.setColour (border);
        g.fillRect (footer.getX(), footer.getBottom() - 1.0f, footer.getWidth(), 1.0f);

        const auto session = backend.getSession();
        const auto cache = session != nullptr ? session->getRenderCache() : nullptr;
        const auto status = lastStatus;
        juce::String title, detail;
        auto accent = mint;
        bool showProgress = false;
        float progress = 0.0f;
        bool detailIsError = false;
        bool twoLineDetail = false;

        if (lastClip.valid && lastClip.timeStretched)
        {
            title = "Time-stretched clip is unsupported";
            detail = "Set the item playrate to 1.0 (un-stretch it). Cached stems and Original are muted; Separate, export and stem drags are disabled.";
            accent = errorRed;
            detailIsError = true;
            twoLineDetail = true;
            showProgress = status.isBusy();
            progress = juce::jlimit (0.0f, 1.0f, status.progress);
        }
        else if (modelFeedbackActive)
        {
            title = modelFeedbackTitle;
            detail = modelFeedbackDetail;
            accent = modelFeedbackIsError ? errorRed : coral;
            detailIsError = modelFeedbackIsError;
            showProgress = ! modelFeedbackIsError;
            progress = modelFeedbackProgress;
            twoLineDetail = modelFeedbackIsError;
        }
        else if (status.isBusy())
        {
            title = status.message.isNotEmpty() ? status.message : "Separating clip";
            detail = status.cancelable
                         ? (status.environment.isNotEmpty() ? status.environment : "Preparing Metal worker")
                         : juce::String ("Committing the final result  /  Cancel is disabled");
            accent = coral;
            showProgress = true;
            progress = juce::jlimit (0.0f, 1.0f, status.progress);
        }
        else if (status.phase == Phase::Failed)
        {
            title = status.errorTitle.isNotEmpty() ? status.errorTitle : (status.message.isNotEmpty() ? status.message : "Separation failed");
            detail = firstLine (status.errorDetail);
            accent = errorRed;
            detailIsError = true;
            if (ensembleState.pending)
            {
                // The error stays the headline, but make clear that the loaded
                // result did not change and the target is still unapplied.
                juce::StringArray parts;
                const auto errorLine = firstLine (status.errorDetail);
                if (errorLine.isNotEmpty())
                    parts.add (errorLine);
                parts.add ("Loaded result unchanged: " + appliedResultDescription());
                parts.add ("Pending target " + formatEnsembleSplit (ensembleState.targetMix) + "; " + pendingHint());
                detail = parts.joinIntoString ("  /  ");
                twoLineDetail = true;
            }
        }
        else if (! backendReady)
        {
            title = "Metal backend not installed";
            detail = "Run scripts/install_local.sh to restore the packaged runtime.";
            accent = errorRed;
            detailIsError = true;
        }
        else if (status.phase == Phase::Cancelled)
        {
            title = "Separation cancelled";
            if (ensembleState.pending)
            {
                detail = "Loaded result kept: " + appliedResultDescription() + "  /  " + pendingHint();
                twoLineDetail = true;
            }
            else
                detail = cache != nullptr ? "Previous stems remain available in their tracks." : "The clip is unchanged.";
            accent = amber;
        }
        else if (status.phase == Phase::Complete && cache != nullptr)
        {
            if (ensembleState.pending)
            {
                // The completed job is the loaded result; do not let an old
                // "Mix updated" message speak for an unapplied target split.
                title = "Pending target  /  " + targetEnsembleName() + "  /  "
                      + formatEnsembleSplit (ensembleState.targetMix) + "  /  not applied yet";
                detail = "Loaded result: " + appliedResultDescription() + "  /  " + pendingHint();
                accent = amber;
                twoLineDetail = true;
            }
            else
            {
                title = status.message.isNotEmpty() ? status.message : "Stems ready";
                detail = cache->modelName;
                if (cache->isEnsemble)
                    detail += "  /  " + formatEnsembleSplit (cache->ensembleMix);
                detail += "  /  " + juce::String (static_cast<int> (cache->stems.size())) + " stems  /  ";
                detail += standaloneMode ? "Drag a stem to a folder or your DAW"
                                         : "Drag a stem into your DAW";
                accent = mint;
                showProgress = true;
                progress = 1.0f;
            }
        }
        else if (cache != nullptr)
        {
            if (ensembleState.pending)
            {
                title = "Pending target  /  " + targetEnsembleName() + "  /  "
                      + formatEnsembleSplit (ensembleState.targetMix) + "  /  not applied yet";
                detail = "Loaded result: " + appliedResultDescription() + "  /  " + pendingHint();
                accent = amber;
                twoLineDetail = true;
            }
            else
            {
                title = "Cached stems loaded";
                detail = cache->modelName;
                if (cache->isEnsemble)
                    detail += "  /  " + formatEnsembleSplit (cache->ensembleMix);
                detail += "  /  ";
                detail += standaloneMode ? "Drag a stem to a folder or your DAW"
                                         : "Drag a stem into your DAW";
            }
        }
        else if (standaloneMode && ! lastClip.valid)
        {
            title = "Open or drop an audio file";
            detail = "WAV, AIFF, FLAC or MP3  /  Everything runs locally on Metal";
            accent = amber;
        }
        else if (! araBound || ! lastClip.valid)
        {
            title = "Waiting for an ARA audio source";
            detail = araBound ? "No clip is assigned to this instance." : "Insert Stemline on an audio item in REAPER.";
            accent = amber;
        }
        else
        {
            title = "Ready";
            if (ensembleMode)
            {
                const auto ensemble = session != nullptr ? session->getEnsembleSettings() : EnsembleSettings {};
                const auto* infoA = ModelCatalog::find (ensemble.modelAId);
                const auto* infoB = ModelCatalog::find (ensemble.modelBId);
                detail = (infoA != nullptr && infoB != nullptr
                              ? infoA->name + " + " + infoB->name + " selected  /  " + formatEnsembleSplit (ensemble.mixAmount)
                              : juce::String ("Choose two four-stem models"))
                       + "  /  Metal backend ready";
            }
            else
            {
                const auto* info = ModelCatalog::find (selectedModelId);
                detail = (info != nullptr ? info->name + " selected" : juce::String ("Select a model")) + "  /  Metal backend ready";
            }
            accent = mint;
        }

        const int leftX = 16;
        const int right = sourcesButton.getX() - 16;
        const int width = juce::jmax (120, right - leftX - 4);
        g.setColour (accent);
        g.fillEllipse (static_cast<float> (leftX), static_cast<float> (actionRect.getY() + 13), 6.0f, 6.0f);
        g.setColour (textPrimary);
        g.setFont (uiFont (11.5f, true));
        g.drawFittedText (title, leftX + 14, actionRect.getY() + 7, width - 14, 18, juce::Justification::centredLeft, 1, 0.84f);
        g.setColour (detailIsError ? errorRed.withAlpha (0.88f) : textSecondary.withAlpha (0.84f));
        g.setFont (uiFont (9.4f, false));
        if (twoLineDetail)
            g.drawFittedText (detail, leftX + 14, actionRect.getY() + 22, width - 14, 23,
                              juce::Justification::centredLeft, 2, 0.86f);
        else
            g.drawFittedText (detail, leftX + 14, actionRect.getY() + 24, width - 14, 15,
                              juce::Justification::centredLeft, 1, 0.86f);

        if (showProgress)
        {
            const juce::Rectangle<float> track (static_cast<float> (leftX + 14), static_cast<float> (actionRect.getBottom() - 8), static_cast<float> (width - 14), 3.0f);
            g.setColour (juce::Colour (0xff101316));
            g.fillRoundedRectangle (track, 1.5f);
            if (progress > 0.001f)
            {
                g.setColour (accent);
                g.fillRoundedRectangle (track.withWidth (juce::jmax (3.0f, track.getWidth() * progress)), 1.5f);
            }
        }
    }

    void drawToast (juce::Graphics& g)
    {
        if (toastMessage.isEmpty() || juce::Time::getMillisecondCounterHiRes() > toastExpiryMs)
            return;
        const auto width = static_cast<float> (juce::jmin (384, juce::jmax (180, clipRect.getWidth() - 80)));
        const juce::Rectangle<float> toast (static_cast<float> (clipRect.getCentreX()) - width * 0.5f,
                                            static_cast<float> (clipRect.getBottom()) - 38.0f, width, 26.0f);
        g.setColour (juce::Colour (0xff282e34));
        g.fillRoundedRectangle (toast, 3.0f);
        g.setColour ((toastIsError ? errorRed : mint).withAlpha (0.64f));
        g.drawRoundedRectangle (toast.reduced (0.5f), 3.0f, 1.0f);
        g.setColour (textPrimary);
        g.setFont (uiFont (10.5f, false));
        g.drawFittedText (toastMessage, toast.toNearestInt().reduced (12, 0), juce::Justification::centred, 1, 0.82f);
    }

public:
    StemlineEditorView& owner;
    EditorBackend& backend;
    TrackPanel tracks;
    PillButton exportButton;
    PillButton primaryButton;
    PillButton sourcesButton;
    EnsembleTab ensembleTab;
    SelectorButton selectorA;
    SelectorButton selectorB;
    MixSlider mixSlider;
    std::vector<std::unique_ptr<GroupTab>> groupTabs;
    std::vector<std::unique_ptr<ModelTab>> modelTabs;
    std::unique_ptr<ModelSourcesPanel> sourcesPanel;
    std::unique_ptr<ExportPanel> exportPanel;
    JobStatus lastStatus;
    ClipInfo lastClip;
    std::shared_ptr<const WaveformOverview> sourceOverview;
    std::shared_ptr<const WaveformOverview> partialOverview;
    std::shared_ptr<const WaveformOverview> finalOverview;
    juce::String modelFeedbackTitle;
    juce::String modelFeedbackDetail;
    bool modelFeedbackActive = false;
    bool modelFeedbackIsError = false;
    float modelFeedbackProgress = 0.0f;
    juce::String selectedModelId;
    juce::String activeGroupId;
    juce::String laidOutGroupId;
    juce::String resultModelName;
    const Session* playheadSession = nullptr;
    juce::uint64 playheadSequence = 0;
    double playheadLastUpdateMs = 0.0;
    float playheadFraction = -1.0f;
    bool playheadPlaying = false;
    bool playheadReported = false;
    bool araBound = false;
    bool standaloneMode = false;
    bool hasResults = false;
    bool backendReady = false;
    bool ensembleMode = false;
    bool ensembleLaidOut = false;
    // Latest snapshot of loaded-vs-target ensemble state, refreshed every tick.
    EnsembleBlendState ensembleState;
    double lastMixChangeMs = 0.0;
    juce::String autoReblendAttemptKey;
    juce::String lastReblendAttemptKey;
    juce::String lastReblendJobId;
    juce::String failedReblendKey;
    std::map<juce::String, juce::String> lastModelByGroup;
    int modelTabsStartX = 188;
    int margin = 12;
    juce::Rectangle<int> clipRect;
    juce::Rectangle<int> actionRect;
    juce::String pendingExportToast;
    juce::String toastMessage;
    bool toastIsError = false;
    double toastExpiryMs = 0.0;
};

StemlineEditorView::StemlineEditorView (EditorBackend& backend)
    : editorBackend (backend)
{
    setOpaque (true);
    impl = std::make_unique<EditorImpl> (*this, editorBackend);
    impl->initialise();
    startTimerHz (30);
}

StemlineEditorView::~StemlineEditorView()
{
    stopTimer();
    impl.reset();
}

void StemlineEditorView::paint (juce::Graphics& g)
{
    if (impl != nullptr)
        impl->paint (g, getLocalBounds());
}

void StemlineEditorView::resized()
{
    if (impl != nullptr)
        impl->layout (getLocalBounds());
}

void StemlineEditorView::timerCallback()
{
    if (impl != nullptr)
    {
        impl->tick();
        repaint();
    }
}
} // namespace stemline
