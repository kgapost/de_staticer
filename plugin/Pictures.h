// The two pictures in the window: the input level, and where the reduction happens.
#pragma once
#include "Dips.h"
#include "Emphasis.h"
#include "Reduction.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <optional>
#include <utility>

namespace colours
{
const juce::Colour surface { 0xff11161c }, grid { 0xff2b343d }, text { 0xffc9d1d9 }, quiet { 0xff8b96a1 },
                   blue { 0xff3987e5 }, amber { 0xffe0a030 }, red { 0xffe5484d };
}

// Moves a slider from a picture, so that the DAW sees one movement of the mouse as one change.
class SliderDrag
{
public:
    void start (juce::Slider& s) { slider = &s; notification.emplace (s); }
    void move (double value) { if (slider != nullptr) slider->setValue (value, juce::sendNotificationSync); }
    void stop() { notification.reset(); slider = nullptr; }
    juce::Slider* slider = nullptr;

private:
    std::optional<juce::Slider::ScopedDragNotification> notification;
};

// A line that can be moved with the mouse, fatter in the middle.
inline void drawHandle (juce::Graphics& g, float x, float top, float bottom, float middle, float size)
{
    g.setColour (colours::text);
    g.fillRect (x - 0.75f, top, 1.5f, bottom - top);
    g.fillRoundedRectangle (x - 4.0f, middle - size / 2.0f, 8.0f, size, 3.0f);
}

inline juce::String hertz (double f)
{
    return f < 1000.0 ? juce::String (juce::roundToInt (f)) + " Hz" : juce::String (f / 1000.0, f < 10000.0 ? 2 : 1) + " kHz";
}

// The frequencies in the picture: 30 Hz to 20 kHz, every octave equally wide.
constexpr float lowestHertz = 30.0f, highestHertz = 20000.0f;
inline float hertzToX (juce::Rectangle<float> area, float f)
{
    return area.getX() + area.getWidth() * std::log (f / lowestHertz) / std::log (highestHertz / lowestHertz);
}
inline float xToHertz (juce::Rectangle<float> area, float x)
{
    return lowestHertz * std::pow (highestHertz / lowestHertz, juce::jlimit (0.0f, 1.0f, (x - area.getX()) / area.getWidth()));
}

// The settings of one band of the emphasis. Never shown: they connect the picture to the settings.
struct BandSliders { juce::Slider gain, frequency, q; };

inline juce::String decibels (double v) { return juce::String (v > 0.0 ? "+" : "") + juce::String (v, 1) + " dB"; }

// The emphasis on top of the heatmap ("area"), +10 dB at the top and -16 dB at the bottom: the curve of all bands
// together, and a dot for every band that can be moved with the mouse. As an equalizer, it turns red when the
// sound gets louder than 0 dB.
class EmphasisCurve
{
public:
    static constexpr int count = (int) std::tuple_size<Bands>::value;
    static juce::String letter (int band) { return juce::StringArray { "L", "1", "2", "3", "H" }[band]; }
    static juce::String name (int band) { return juce::StringArray { "Low shelf", "Bell 1", "Bell 2", "Bell 3", "High shelf" }[band]; }

    explicit EmphasisCurve (std::array<BandSliders, count>& s) : sliders (s) {}
    BandSliders& of (int band) { return sliders[(size_t) band]; }
    int marked = -1;  // the band whose little window is open
    bool isEqualizer = false;  // one hears it as an equalizer

    Bands settings() const
    {
        auto bands = normalBands();
        for (size_t b = 0; b < bands.size(); ++b)
            bands[b] = { bands[b].kind, (float) sliders[b].gain.getValue(), (float) sliders[b].frequency.getValue(), (float) sliders[b].q.getValue() };
        return bands;
    }

    // Takes the highest peak since the last call. Call it 30 times per second. The warning stays until
    // 2 seconds of sound were not too loud. Silence and a stopped DAW do not count, because they do
    // not show that it is fine now.
    void update (float peak)
    {
        const auto bands = settings();
        if (! (bands == judged))
        {
            judged = bands;
            tooLoud = 0.0f;
        }
        if (peak > 1.0f)
        {
            const float over = 20.0f * std::log10 (peak);
            tooLoud = warning > 0 ? juce::jmax (tooLoud, over) : over;
            warning = 2 * 30;
        }
        else if (! isEqualizer || ! isOn (bands))
            warning = 0;
        else if (peak > 0.001f)  // -60 dB
            warning = juce::jmax (0, warning - 1);
    }

    bool isTooLoud() const { return warning > 0; }
    juce::String warningText() const { return tooLoud > 0.0f ? "CLIP: " + juce::String (tooLoud, 1) + " dB over" : juce::String ("CLIP: checking"); }
    juce::Colour colour() const { return isTooLoud() ? colours::red : isOn (settings()) ? colours::amber : colours::text; }

    void paint (juce::Graphics& g, juce::Rectangle<float> area) const
    {
        const juce::Graphics::ScopedSaveState keepFont (g);
        const auto bands = settings();
        const bool on = isOn (bands);
        std::array<BandFilter, count> filters;
        for (size_t b = 0; b < bands.size(); ++b)
            filters[b] = BandFilter (bands[b], 48000.0);
        juce::Path line;
        for (float x = area.getX(); x <= area.getRight(); x += 1.0f)
        {
            float db = 0.0f;
            for (const auto& f : filters)
                db += f.at (xToHertz (area, x));
            const float y = juce::jlimit (area.getY(), area.getBottom(), toY (area, db));  // together they can be more
            x == area.getX() ? line.startNewSubPath (x, y) : line.lineTo (x, y);
        }
        if (on)
        {
            auto fill = line;
            fill.lineTo (area.getRight(), toY (area, 0.0f));
            fill.lineTo (area.getX(), toY (area, 0.0f));
            fill.closeSubPath();
            g.setColour (colour().withAlpha (0.18f));
            g.fillPath (fill);
        }
        g.setColour (colours::text.withAlpha (0.25f));
        g.drawHorizontalLine (juce::roundToInt (toY (area, 0.0f)), area.getX(), area.getRight());
        // The dark edge keeps it visible on a bright heatmap.
        g.setColour (colours::surface.withAlpha (on ? 0.7f : 0.4f));
        g.strokePath (line, juce::PathStrokeType (on ? 4.0f : 3.0f));
        g.setColour (colour().withAlpha (on ? 1.0f : 0.45f));
        g.strokePath (line, juce::PathStrokeType (on ? 2.0f : 1.0f));
        g.setFont (juce::FontOptions (11.0f, juce::Font::bold));
        for (int b = 0; b < count; ++b)
            if (b != marked)
                paintDot (g, area, b, bands[(size_t) b].isOn());
        if (marked >= 0)
            paintDot (g, area, marked, bands[(size_t) marked].isOn());  // on top of the others
    }

    // The dot under the mouse, or -1.
    int dotAt (juce::Rectangle<float> area, juce::Point<float> mouse, float reach = 14.0f) const
    {
        int nearest = -1;
        float least = reach;
        for (int i = 0; i < count; ++i)
        {
            const int b = (juce::jmax (0, marked) + i) % count;  // the marked one first, for dots on top of each other
            const float distance = mouse.getDistanceFrom (dot (area, b));
            if (distance < least)
            {
                nearest = b;
                least = distance;
            }
        }
        return nearest;
    }
    bool isMoving() const { return upwards.slider != nullptr; }
    void start (juce::Rectangle<float> area, juce::Point<float> mouse, int band)
    {
        grabbed = mouse - dot (area, band);
        sideways.start (sliders[(size_t) band].frequency);
        upwards.start (sliders[(size_t) band].gain);
    }
    void move (juce::Rectangle<float> area, juce::Point<float> mouse)
    {
        const auto p = mouse - grabbed;
        sideways.move (xToHertz (area, p.x));
        upwards.move (juce::jlimit (lowestGain, highestGain, highestGain - (highestGain - lowestGain) * (p.y - area.getY() - edge) / (area.getHeight() - 2.0f * edge)));
    }
    void stop()
    {
        sideways.stop();
        upwards.stop();
    }
    juce::Point<float> dot (juce::Rectangle<float> area, int band) const
    {
        const auto& s = sliders[(size_t) band];
        return { hertzToX (area, (float) s.frequency.getValue()), toY (area, (float) s.gain.getValue()) };
    }
    void switchOff (int band) { set (sliders[(size_t) band].gain, 0.0); }
    void turnWheel (int band, float up)
    {
        auto& q = sliders[(size_t) band].q;
        set (q, q.getValue() * std::pow (2.0, (double) up));
    }

private:
    static constexpr float edge = 9.0f;  // pixels above the highest and below the lowest gain

    static float toY (juce::Rectangle<float> area, float db) 
    {
        return area.getY() + edge + (area.getHeight() - 2.0f * edge) * (highestGain - db) / (highestGain - lowestGain);
    }
    void paintDot (juce::Graphics& g, juce::Rectangle<float> area, int band, bool on) const
    {
        const auto place = juce::Rectangle<float> (15.0f, 15.0f).withCentre (dot (area, band));
        g.setColour (band == marked ? juce::Colours::white : colours::surface);
        g.fillEllipse (place.expanded (2.0f));
        g.setColour (on ? colour() : colours::surface);
        g.fillEllipse (place);
        if (! on)
        {
            g.setColour (colours::quiet);
            g.drawEllipse (place.reduced (0.5f), 1.0f);
        }
        g.setColour (on ? colours::surface : colours::text);
        g.drawText (letter (band), place, juce::Justification::centred, false);
    }
    static void set (juce::Slider& slider, double value)
    {
        SliderDrag once;
        once.start (slider);
        once.move (value);
        once.stop();
    }

    std::array<BandSliders, count>& sliders;
    SliderDrag sideways, upwards;
    juce::Point<float> grabbed;
    Bands judged = normalBands();  // the settings that the warning is about
    float tooLoud = 0.0f;
    int warning = 0;
};

// A number that can be dragged up and down, turned with the mouse wheel, or typed after a double-click.
class NumberField final : public juce::Label
{
public:
    explicit NumberField (std::function<juce::String (double)> f) : format (std::move (f))
    {
        setEditable (false, true, false);
        setJustificationType (juce::Justification::centred);
        setMouseCursor (juce::MouseCursor::UpDownResizeCursor);
        setTooltip ("Drag it up or down (slower with Shift), use the mouse wheel, or double-click it to type.");
    }
    void follow (juce::Slider& s)
    {
        if (slider != &s)
            hideEditor (true);
        slider = &s;
        refresh();
    }
    void refresh()
    {
        if (slider != nullptr && ! isBeingEdited())
            setText (format (slider->getValue()), juce::dontSendNotification);
    }
    bool isInUse() const { return isBeingEdited() || drag.slider != nullptr; }

    void paint (juce::Graphics& g) override
    {
        g.setColour (colours::grid.brighter (isMouseOver() || isInUse() ? 0.25f : 0.0f));
        g.fillRoundedRectangle (getLocalBounds().toFloat(), 3.0f);
        if (isBeingEdited())
            return;
        g.setColour (juce::Colours::white);
        g.setFont (13.0f);
        g.drawText (getText(), getLocalBounds(), juce::Justification::centred, false);
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        if (slider == nullptr || isBeingEdited())
            return;
        drag.start (*slider);
        place = slider->valueToProportionOfLength (slider->getValue());
        last = e.position;
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        const auto way = e.position - last;
        last = e.position;
        turn ((way.x - way.y) / (e.mods.isShiftDown() ? 2000.0 : 250.0));
    }
    void mouseUp (const juce::MouseEvent&) override { drag.stop(); }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        if (slider == nullptr || isInUse())
            return;
        drag.start (*slider);
        place = slider->valueToProportionOfLength (slider->getValue());
        turn ((wheel.isReversed ? -wheel.deltaY : wheel.deltaY) * 0.1);
        drag.stop();
    }

protected:
    void textWasEdited() override
    {
        const auto text = getText().replaceCharacter (',', '.');
        if (slider != nullptr && text.containsAnyOf ("0123456789"))  // "1.8k" is 1800
        {
            drag.start (*slider);
            drag.move (text.retainCharacters ("-0123456789.").getDoubleValue() * (text.containsIgnoreCase ("k") ? 1000.0 : 1.0));
            drag.stop();
        }
    }
    void editorAboutToBeHidden (juce::TextEditor* e) override
    {
        juce::Label::editorAboutToBeHidden (e);
        repaint();
    }

private:
    void turn (double way)
    {
        place = juce::jlimit (0.0, 1.0, place + way);
        drag.move (slider->proportionOfLengthToValue (place));
        refresh();
    }

    std::function<juce::String (double)> format;
    juce::Slider* slider = nullptr;
    SliderDrag drag;
    double place = 0.0;  // of the value in its range, 0 to 1. Kept here, because the slider rounds it.
    juce::Point<float> last;
};

// Click it to hear only one area, and again to stop. Or hold it, and it stops when you let go.
class Ear final : public juce::Component, public juce::SettableTooltipClient
{
public:
    Ear() { setTooltip ("Hear only this area of the sound that comes in (with Delta: of what is removed). Click to switch it on or off, or hold it."); }
    std::function<void (bool)> onSwitch;
    void setOn (bool now)
    {
        if (std::exchange (on, now) != now)
            repaint();
    }
    void paint (juce::Graphics& g) override
    {
        const auto area = getLocalBounds().toFloat();
        g.setColour (on ? colours::blue : colours::grid.brighter (isMouseOver() ? 0.25f : 0.0f));
        g.fillRoundedRectangle (area, 3.0f);
        juce::Path outside, inside;  // drawn in a square of 24
        outside.startNewSubPath (6.5f, 10.0f);
        outside.cubicTo (6.5f, 5.5f, 9.2f, 2.8f, 12.8f, 2.8f);
        outside.cubicTo (16.6f, 2.8f, 19.2f, 5.6f, 19.2f, 9.2f);
        outside.cubicTo (19.2f, 13.2f, 15.6f, 14.0f, 15.0f, 17.2f);
        outside.cubicTo (14.6f, 19.6f, 13.2f, 21.2f, 11.0f, 21.2f);
        outside.cubicTo (8.9f, 21.2f, 7.6f, 19.7f, 7.6f, 17.8f);
        inside.startNewSubPath (9.9f, 10.2f);
        inside.cubicTo (9.9f, 7.6f, 11.2f, 6.2f, 12.9f, 6.2f);
        inside.cubicTo (14.7f, 6.2f, 15.8f, 7.5f, 15.8f, 9.2f);
        inside.cubicTo (15.8f, 11.4f, 12.6f, 11.4f, 12.6f, 14.2f);
        const float scale = juce::jmin (area.getWidth(), area.getHeight()) / 26.0f;
        const auto fit = juce::AffineTransform::translation (-12.8f, -12.0f).scaled (scale).translated (area.getCentre());
        g.setColour (on || isMouseOver() ? juce::Colours::white : colours::text);
        for (auto* path : { &outside, &inside })
            g.strokePath (*path, juce::PathStrokeType (2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded), fit);
    }
    void mouseEnter (const juce::MouseEvent&) override { repaint(); }
    void mouseExit (const juce::MouseEvent&) override { repaint(); }
    void mouseDown (const juce::MouseEvent&) override
    {
        wasOn = on;
        pressed = juce::Time::getMillisecondCounter();
        change (true);
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (wasOn || juce::Time::getMillisecondCounter() - pressed > 400)
            change (false);
    }

private:
    void change (bool now)
    {
        setOn (now);
        if (onSwitch != nullptr)
            onSwitch (now);
    }
    bool on = false, wasOn = false;
    juce::uint32 pressed = 0;
};

// The little window next to the dot of a band: its numbers, and the ear.
class BandPanel final : public juce::Component
{
public:
    BandPanel()
    {
        for (juce::Component* c : std::initializer_list<juce::Component*> { &frequency, &gain, &q, &ear })
            addAndMakeVisible (c);
        setSize (216, 72);
    }
    void show (int number, BandSliders& s)
    {
        band = number;
        frequency.follow (s.frequency);
        gain.follow (s.gain);
        q.follow (s.q);
        repaint();
    }
    void refresh()
    {
        for (auto* f : { &frequency, &gain, &q })
            f->refresh();
    }
    bool isInUse() const { return isMouseOverOrDragging (true) || frequency.isInUse() || gain.isInUse() || q.isInUse(); }
    void paint (juce::Graphics& g) override
    {
        const auto area = getLocalBounds().toFloat().reduced (0.5f);
        g.setColour (colours::surface.withAlpha (0.88f));
        g.fillRoundedRectangle (area, 6.0f);
        g.setColour (colours::quiet);
        g.drawRoundedRectangle (area, 6.0f, 1.0f);
        g.setColour (colours::text);
        g.setFont (juce::FontOptions (13.0f, juce::Font::bold));
        g.drawText (EmphasisCurve::name (band), 10, 6, 150, 20, juce::Justification::centredLeft);
        g.setColour (colours::quiet);
        g.setFont (juce::FontOptions (11.0f));
        for (auto& [field, name] : std::initializer_list<std::pair<const juce::Component*, const char*>> { { &frequency, "Freq" }, { &gain, "Gain" }, { &q, "Q" } })
            g.drawText (name, field->getBounds().translated (0, 21).withHeight (13), juce::Justification::centred);
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (8, 6);
        ear.setBounds (area.removeFromTop (20).removeFromRight (26));
        area.removeFromTop (5);
        auto line = area.removeFromTop (20);
        const int third = (line.getWidth() - 8) / 3;
        for (auto* f : { &frequency, &gain, &q })
        {
            f->setBounds (line.removeFromLeft (third));
            line.removeFromLeft (4);
        }
    }

    int band = 0;
    NumberField frequency { [] (double v) { return hertz (v); } },
                gain { [] (double v) { return decibels (v); } },
                q { [] (double v) { return juce::String (v, 2); } };
    Ear ear;
};

// Top: a heatmap of the last 10 seconds, newest at the top. Below: the average reduction, the same that Freeze takes.
// The two lines are the limits of the reduction, and can be moved with the mouse. So can the emphasis on the heatmap.
class ReductionPicture final : public juce::Component
{
public:
    ReductionPicture (std::array<Reduction, 2>& r, juce::Slider& lowSlider, juce::Slider& highSlider, EmphasisCurve& e, std::atomic<int>& heardBand)
        : reductions (r), low (lowSlider), high (highSlider), emphasis (e), preview (heardBand)
    {
        addChildComponent (panel);
        panel.ear.onSwitch = [this] (bool on) { preview = on ? panel.band : -1; };
        for (size_t c = 0; c < 2; ++c)
            seen[c] = reductions[c].written;
        juce::ColourGradient g;
        g.addColour (0.0, colours::surface);
        g.addColour (0.3, juce::Colour (0xff184f95));
        g.addColour (0.65, colours::blue);
        g.addColour (1.0, juce::Colour (0xffdcebff));
        for (size_t i = 0; i < ramp.size(); ++i)
            ramp[i] = g.getColourAtPosition ((double) i / (double) (ramp.size() - 1));
        heat.clear (heat.getBounds(), colours::surface);
    }

    ~ReductionPicture() override { preview = -1; }

    // Draws a second line: the dips that would be exported to Pro-Q 4, with a dot on every one.
    void setDips (const Resonances& r)
    {
        const auto& dips = r.dips;
        dots.clear();
        for (const auto& d : dips)
            dots.push_back (d.frequency);
        dipsTitle = "Frozen.  White: " + juce::String (dips.size())
                        + (r.found > (int) dips.size() ? " of " + juce::String (r.found) : juce::String())
                        + (r.found == 1 ? " dip for Pro-Q 4" : " dips for Pro-Q 4");
        approximation.clear();
        if (! dips.empty())
            for (int c = 0; c < columns; ++c)
            {
                float db = 0.0f;
                for (const auto& d : dips)
                    db -= d.at (lowest * std::pow (highest / lowest, ((float) c + 0.5f) / columns));
                approximation.push_back (db);
            }
    }

    // Takes the new blocks from the audio thread. Call it 30 times per second.
    void update (int numChannels, bool bypassed, bool isFrozen, float strength)
    {
        frozen = isFrozen;
        updatePanel();
        updateCurve (bypassed ? 0 : numChannels, strength);

        // Count the blocks, not the time: some DAWs calculate many blocks at once.
        unsigned blocks = numChannels > 0 ? Reduction::rows : 0;
        for (size_t c = 0; (int) c < numChannels; ++c)
        {
            const unsigned written = reductions[c].written;
            if (written - seen[c] > Reduction::rows - 8)
                seen[c] = written - 8;  // the window was late
            blocks = juce::jmin (blocks, written - seen[c]);
        }
        for (; blocks > 0; --blocks)
        {
            for (size_t c = 0; (int) c < numChannels; ++c)
            {
                const auto& row = reductions[c].row[seen[c]++ % Reduction::rows];
                if (! bypassed)
                    for (size_t b = 0; b < fresh.size(); ++b)
                        fresh[b] = juce::jmax (fresh[b], row[b].load (std::memory_order_relaxed));
            }
            if (++merged == 3)  // 3 blocks are 64 ms
            {
                addRow();
                merged = 0;
            }
        }
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (colours::surface);
        const auto lower = curveArea(), upper = heatArea();
        g.setFont (12.0f);

        for (int db : { 0, 10, 20 })
        {
            const float y = lower.getY() + lower.getHeight() * (float) db / range;
            g.setColour (colours::grid);
            g.drawHorizontalLine ((int) y, lower.getX(), lower.getRight());
            g.setColour (colours::quiet);
            g.drawText (db == 0 ? "0 dB" : "-" + juce::String (db), 0, (int) y - 7, margin - 5, 14, juce::Justification::centredRight);
        }
        for (float f : { 30.0f, 100.0f, 300.0f, 1000.0f, 3000.0f, 10000.0f, 20000.0f })
        {
            const float x = toX (f);
            g.setColour (colours::grid);
            g.drawVerticalLine ((int) x, lower.getY(), lower.getBottom());
            g.setColour (colours::quiet);
            g.drawText (f < 1000.0f ? juce::String ((int) f) : juce::String ((int) f / 1000) + "k",
                        (int) x - 20, (int) lower.getBottom() + 3, 40, 14, juce::Justification::centred);
        }

        juce::Path line;
        for (int c = 0; c < columns; ++c)
        {
            const float x = lower.getX() + lower.getWidth() * ((float) c + 0.5f) / columns;
            const float y = lower.getY() + lower.getHeight() * juce::jmin (1.0f, curve[(size_t) c] / range);
            c == 0 ? line.startNewSubPath (x, y) : line.lineTo (x, y);
        }
        auto fill = line;
        fill.lineTo (lower.getTopRight());
        fill.lineTo (lower.getTopLeft());
        fill.closeSubPath();
        g.setColour (colours::blue.withAlpha (0.25f));
        g.fillPath (fill);
        g.setColour (colours::blue);
        g.strokePath (line, juce::PathStrokeType (2.0f));
        if (! approximation.empty())
        {
            juce::Path dips;
            for (int c = 0; c < columns; ++c)
            {
                const float x = lower.getX() + lower.getWidth() * ((float) c + 0.5f) / columns;
                const float y = lower.getY() + lower.getHeight() * juce::jmin (1.0f, approximation[(size_t) c] / range);
                c == 0 ? dips.startNewSubPath (x, y) : dips.lineTo (x, y);
            }
            g.setColour (colours::text);
            g.strokePath (dips, juce::PathStrokeType (1.2f));
            for (float f : dots)
            {
                const auto c = (size_t) juce::jlimit (0, columns - 1, (int) ((toX (f) - lower.getX()) / lower.getWidth() * columns));
                const float y = lower.getY() + lower.getHeight() * juce::jmin (1.0f, approximation[c] / range);
                g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ toX (f), y }));
            }
        }

        // The picture is a ring: the newest row is just above "next".
        const int x = (int) upper.getX(), w = (int) upper.getWidth(), y = (int) upper.getY(), h = (int) upper.getHeight();
        const int split = h * (times - next) / times;
        g.drawImage (heat, x, y, w, split, 0, next, columns, times - next);
        if (next > 0)
            g.drawImage (heat, x, y + split, w, h - split, 0, 0, columns, next);
        g.setColour (colours::quiet);
        g.drawText ("now", 0, y, margin - 5, 14, juce::Justification::centredRight);
        g.drawText ("10 s", 0, y + h - 14, margin - 5, 14, juce::Justification::centredRight);

        const auto both = upper.getUnion (lower);
        const float lowX = toX ((float) low.getValue()), highX = toX ((float) high.getValue());
        g.setColour (juce::Colour (0xff000000).withAlpha (0.6f));
        g.fillRect (both.withRight (lowX));
        g.fillRect (both.withLeft (highX));
        const float middle = upper.getBottom() + 2.0f;
        drawHandle (g, lowX, both.getY(), both.getBottom(), middle, 26.0f);
        drawHandle (g, highX, both.getY(), both.getBottom(), middle, 26.0f);
        emphasis.paint (g, upper);
        const auto label = [&] (const juce::Slider& s, float x)
        {
            const juce::String text = hertz (s.getValue());
            const float width = 58.0f, left = x + 8.0f + width < both.getRight() ? x + 8.0f : x - 8.0f - width;
            g.setColour (colours::surface.withAlpha (0.85f));
            g.fillRoundedRectangle (left, middle - 9.0f, width, 18.0f, 3.0f);
            g.setColour (colours::text);
            g.setFont (12.0f);
            g.drawText (text, juce::Rectangle<float> (left, middle - 9.0f, width, 18.0f), juce::Justification::centred);
        };
        if (low.getValue() > lowest || drag.slider == &low)
            label (low, lowX);
        if (high.getValue() < highest || drag.slider == &high)
            label (high, highX);

        paintHeader (g);
        if (hover >= 0.0f && drag.slider == nullptr && overDot < 0 && ! emphasis.isMoving())
        {
            g.setColour (colours::text.withAlpha (0.4f));
            g.drawVerticalLine ((int) hover, both.getY(), both.getBottom());
        }
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        const auto area = curveArea();
        hover = e.position.x >= area.getX() && e.position.x <= area.getRight() ? e.position.x : -1.0f;
        overDot = emphasis.dotAt (heatArea(), e.position);
        nearDot = emphasis.dotAt (heatArea(), e.position, 26.0f);
        if (nearDot >= 0 && preview < 0)  // while one band is heard, its window stays
            openPanel (nearDot);
        setMouseCursor (overDot >= 0                     ? juce::MouseCursor::PointingHandCursor
                        : near (e.position.x) != nullptr ? juce::MouseCursor::LeftRightResizeCursor
                                                         : juce::MouseCursor::NormalCursor);
    }
    void mouseExit (const juce::MouseEvent&) override
    {
        hover = -1.0f;
        overDot = nearDot = -1;
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        overDot = emphasis.dotAt (heatArea(), e.position);
        if (overDot >= 0)
        {
            openPanel (overDot);
            emphasis.start (heatArea(), e.position, overDot);
        }
        else if (auto* s = near (e.position.x))
            drag.start (*s);
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (emphasis.isMoving())
            emphasis.move (heatArea(), e.position);
        const double f = toFrequency (e.position.x);
        if (drag.slider == &low)
            drag.move (juce::jmin (f, high.getValue()));
        else if (drag.slider == &high)
            drag.move (juce::jmax (f, low.getValue()));
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        drag.stop();
        emphasis.stop();
    }
    void mouseDoubleClick (const juce::MouseEvent& e) override  // back to no emphasis or no limit
    {
        if (const int band = emphasis.dotAt (heatArea(), e.position); band >= 0)
            emphasis.switchOff (band);
        else if (auto* s = near (e.position.x))
        {
            drag.start (*s);
            drag.move (s == &low ? lowest : highest);
            drag.stop();
        }
    }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& wheel) override
    {
        if (panel.isVisible())
            emphasis.turnWheel (panel.band, wheel.isReversed ? -wheel.deltaY : wheel.deltaY);
    }

private:
    static constexpr int columns = 960, times = 150, margin = 42;
    static constexpr float range = 30.0f, lowest = lowestHertz, highest = highestHertz;

    void openPanel (int band)
    {
        panel.show (band, emphasis.of (band));
        if (preview >= 0)
            preview = band;
        panelRest = 12;
        updatePanel();
    }
    // The little window stays open while the mouse is near its dot or on it, and a moment longer.
    void updatePanel()
    {
        const bool isHeard = preview >= 0;
        if (nearDot >= 0 || emphasis.isMoving() || isHeard || panel.isInUse())
            panelRest = 12;
        else
            panelRest = juce::jmax (0, panelRest - 1);
        panel.setVisible (panelRest > 0);
        emphasis.marked = panelRest > 0 ? panel.band : -1;
        panel.ear.setOn (isHeard);
        panel.refresh();
        if (! panel.isInUse())  // it must not run away from the mouse
        {
            const auto dot = emphasis.dot (heatArea(), panel.band).roundToInt();
            const bool below = dot.y + 14 + panel.getHeight() <= getHeight();
            panel.setTopLeftPosition (juce::jlimit (0, juce::jmax (0, getWidth() - panel.getWidth()), dot.x - panel.getWidth() / 2),
                                      below ? dot.y + 14 : dot.y - 14 - panel.getHeight());
        }
    }

    juce::Rectangle<float> plotArea() const
    {
        return getLocalBounds().withTrimmedLeft (margin).withTrimmedRight (14).withTrimmedTop (26).withTrimmedBottom (20).toFloat();
    }
    juce::Rectangle<float> heatArea() const { return plotArea().withTrimmedBottom (plotArea().getHeight() * 0.48f); }
    juce::Rectangle<float> curveArea() const { return plotArea().withTrimmedTop (plotArea().getHeight() * 0.52f + 4.0f); }

    float toX (float f) const { return hertzToX (curveArea(), f); }
    float toFrequency (float x) const { return xToHertz (curveArea(), x); }
    juce::Slider* near (float x) const
    {
        const float toLow = std::abs (x - toX ((float) low.getValue())), toHigh = std::abs (x - toX ((float) high.getValue()));
        if (juce::jmin (toLow, toHigh) > 8.0f)
            return nullptr;
        if (toLow == toHigh)  // on top of each other: take the one that can still move
            return low.getValue() > 1000.0 ? &low : &high;
        return toLow < toHigh ? &low : &high;
    }

    void paintHeader (juce::Graphics& g) const
    {
        juce::String title = frozen ? (approximation.empty() ? "Reduction, frozen" : dipsTitle) : "Reduction, last 10 seconds.  Below: average of 3 seconds";
        if (preview >= 0)
            title = "You hear only the area of: " + EmphasisCurve::name (preview);
        else if (overDot >= 0 || emphasis.isMoving())
            title = emphasis.isEqualizer ? "Equalizer: drag the dot.  Mouse wheel: Q.  Double-click: off"
                                         : "+6 dB reduces twice as much here, -6 dB half as much.  Wheel: Q";
        else if (hover >= 0.0f)
        {
            const float f = toFrequency (hover);
            const auto c = (size_t) juce::jlimit (0, columns - 1, (int) ((hover - curveArea().getX()) / curveArea().getWidth() * columns));
            title = hertz (f) + ":  average -" + juce::String (curve[c], 1) + " dB,  now -" + juce::String (newest[c], 1) + " dB";
        }
        g.setColour (colours::text);
        g.setFont (13.0f);
        const int x = getWidth() - 14 - 150;
        const auto warning = juce::Rectangle<int> (x - 122, 4, 122, 18);
        const bool tooLoud = emphasis.isTooLoud();
        g.drawText (title, margin, 4, (tooLoud ? warning.getX() - 6 : x) - margin, 18, juce::Justification::centredLeft);
        if (tooLoud)
        {
            g.setColour (colours::red);
            g.fillRoundedRectangle (warning.toFloat(), 3.0f);
            g.setColour (juce::Colours::white);
            g.setFont (juce::FontOptions (13.0f, juce::Font::bold));
            g.drawText (emphasis.warningText(), warning, juce::Justification::centred);
        }

        for (int i = 0; i < 90; ++i)
        {
            g.setColour (ramp[(size_t) (i * 255 / 89)]);
            g.fillRect (x + 18 + i, 9, 1, 8);
        }
        g.setColour (colours::quiet);
        g.setFont (12.0f);
        g.drawText ("0", x, 4, 13, 18, juce::Justification::centredRight);
        g.drawText ("-30 dB", x + 111, 4, 42, 18, juce::Justification::centredLeft);
    }

    // The value of a column from the values of the frequencies. A narrow cut must stay visible.
    static float atColumn (const std::array<float, Reduction::bins>& values, int c)
    {
        const auto bin = [] (float place) { return lowest * std::pow (highest / lowest, place / columns) * 2048.0f / 48000.0f; };
        const float middle = juce::jmin (bin ((float) c + 0.5f), (float) (Reduction::bins - 1));
        const int first = (int) std::ceil (bin ((float) c)), last = juce::jmin ((int) bin ((float) c + 1.0f), Reduction::bins - 1);
        const int below = juce::jmin ((int) middle, Reduction::bins - 2);
        const float part = middle - (float) below;
        float db = values[(size_t) below] * (1.0f - part) + values[(size_t) below + 1] * part;
        for (int b = first; b <= last; ++b)
            db = juce::jmax (db, values[(size_t) b]);
        return db;
    }

    void updateCurve (int numChannels, float strength)
    {
        std::array<float, Reduction::bins> now {};
        for (size_t c = 0; (int) c < numChannels; ++c)
            for (int b = 0; b < Reduction::bins; ++b)
                now[(size_t) b] = juce::jmax (now[(size_t) b], reductions[c].shown (b));
        amounts.set (strength, (float) low.getValue(), (float) high.getValue(), emphasis.settings());
        for (int b = 0; b < Reduction::bins; ++b)
            now[(size_t) b] = juce::jmin (60.0f, now[(size_t) b] * amounts.applied[b]);
        for (int c = 0; c < columns; ++c)
            curve[(size_t) c] += 0.4f * (atColumn (now, c) - curve[(size_t) c]);  // a little smoother
    }

    void addRow()
    {
        next = (next + times - 1) % times;
        juce::Image::BitmapData pixels (heat, 0, next, columns, 1, juce::Image::BitmapData::writeOnly);
        for (int c = 0; c < columns; ++c)
        {
            const float db = atColumn (fresh, c);
            newest[(size_t) c] = db;
            pixels.setPixelColour (c, 0, ramp[(size_t) (255.0f * juce::jlimit (0.0f, 1.0f, db / range))]);
        }
        fresh.fill (0.0f);
    }

    std::array<Reduction, 2>& reductions;
    juce::Slider &low, &high;
    EmphasisCurve& emphasis;
    Amounts amounts;
    BandPanel panel;
    std::atomic<int>& preview;  // the band that one hears alone, or -1
    int panelRest = 0;  // how long the little window stays open
    std::array<unsigned, 2> seen {};
    std::array<float, Reduction::bins> fresh {};
    std::array<float, columns> curve {}, newest {};
    std::array<juce::Colour, 256> ramp;
    std::vector<float> approximation, dots;
    juce::String dipsTitle;
    juce::Image heat { juce::Image::RGB, columns, times, true, juce::SoftwareImageType() };
    SliderDrag drag;
    int next = 0, merged = 0;
    float hover = -1.0f;
    bool frozen = false;
    int overDot = -1, nearDot = -1;  // the band of the dot under the mouse, or near it
};

// The input level compared to the loudness of the music, with the pause threshold on top of it.
class PauseMeter final : public juce::Component
{
public:
    explicit PauseMeter (juce::Slider& s) : threshold (s) {}

    void update (const std::array<Reduction, 2>& reductions, int numChannels)
    {
        channels = juce::jlimit (1, 2, numChannels);
        for (size_t c = 0; c < 2; ++c)
            shown[c] = juce::jmax (reductions[c].level.load(), shown[c] - 2.0f, -100.0f);
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (colours::surface);
        const auto bar = barArea();
        g.setColour (colours::grid);
        g.fillRect (bar);
        const float limit = (float) threshold.getValue();
        const float height = (bar.getHeight() - 2.0f * (float) (channels - 1)) / (float) channels;
        bool pause = true;
        for (int c = 0; c < channels; ++c)
        {
            const float level = shown[(size_t) c];
            pause = pause && level < limit;
            g.setColour (level < limit ? colours::amber : colours::blue);
            g.fillRect (bar.withY (bar.getY() + (float) c * (height + 2.0f)).withHeight (height).withRight (juce::jmax (bar.getX(), toX (level))));
        }
        g.setFont (12.0f);
        g.setColour (colours::quiet);
        for (int db : { -60, -50, -40, -30, -20, -10, 0, 10 })
            g.drawText (juce::String (db), (int) toX ((float) db) - 20, (int) bar.getBottom() + 3, 40, 13, juce::Justification::centred);
        drawHandle (g, toX (limit), bar.getY() - 3.0f, bar.getBottom() + 3.0f, bar.getCentreY(), 18.0f);

        g.setColour (colours::text);
        g.setFont (13.0f);
        const auto header = getLocalBounds().withTrimmedLeft (margin).withTrimmedRight (14).withTrimmedTop (4).withHeight (18);
        g.drawText ("Input level.  Pause threshold: " + juce::String (juce::roundToInt (limit)) + " dB", header, juce::Justification::centredLeft);
        g.drawText (pause ? "Pause: not learning" : "Music: learning", header, juce::Justification::centredRight);
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        setMouseCursor (isNear (e.position.x) ? juce::MouseCursor::LeftRightResizeCursor : juce::MouseCursor::NormalCursor);
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        if (isNear (e.position.x))
            drag.start (threshold);
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        const auto bar = barArea();
        drag.move (lowest + (highest - lowest) * (e.position.x - bar.getX()) / bar.getWidth());
    }
    void mouseUp (const juce::MouseEvent&) override { drag.stop(); }
    void mouseDoubleClick (const juce::MouseEvent& e) override
    {
        if (! isNear (e.position.x))
            return;
        drag.start (threshold);
        drag.move (threshold.getDoubleClickReturnValue());
        drag.stop();
    }

private:
    static constexpr float lowest = -60.0f, highest = 10.0f;
    static constexpr int margin = 42;  // like the picture below it
    juce::Rectangle<float> barArea() const
    {
        return getLocalBounds().withTrimmedLeft (margin).withTrimmedRight (14).withTrimmedTop (28).withTrimmedBottom (20).toFloat();
    }
    float toX (float db) const
    {
        const auto bar = barArea();
        return bar.getX() + bar.getWidth() * juce::jlimit (0.0f, 1.0f, (db - lowest) / (highest - lowest));
    }
    bool isNear (float x) const { return std::abs (x - toX ((float) threshold.getValue())) <= 10.0f; }

    juce::Slider& threshold;
    SliderDrag drag;
    std::array<float, 2> shown { -100.0f, -100.0f };
    int channels = 2;
};
