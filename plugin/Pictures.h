// The two pictures in the window: the input level, and where the reduction happens.
#pragma once
#include "Dips.h"
#include "Emphasis.h"
#include "Reduction.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <cmath>
#include <optional>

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

// The emphasis: a bell on top of the heatmap ("area"), 0 dB in the middle. The dot can be moved with the mouse.
// It turns red when the sound gets louder than 0 dB.
class EmphasisCurve
{
public:
    EmphasisCurve (juce::Slider& f, juce::Slider& g, juce::Slider& width) : frequency (f), gain (g), q (width) {}

    // Takes the highest peak since the last call. Call it 30 times per second. The warning stays until
    // 2 seconds of sound were not too loud. Silence and a stopped DAW do not count, because they do
    // not show that it is fine now.
    void update (float peak)
    {
        const auto bell = settings();
        if (! (bell == judged))
        {
            judged = bell;
            tooLoud = 0.0f;
        }
        if (peak > 1.0f)
        {
            const float over = 20.0f * std::log10 (peak);
            tooLoud = warning > 0 ? juce::jmax (tooLoud, over) : over;
            warning = 2 * 30;
        }
        else if (! bell.isOn())
            warning = 0;
        else if (peak > 0.001f)  // -60 dB
            warning = juce::jmax (0, warning - 1);
    }

    bool isTooLoud() const { return warning > 0; }
    juce::String warningText() const { return tooLoud > 0.0f ? "CLIP: " + juce::String (tooLoud, 1) + " dB over" : juce::String ("CLIP: checking"); }
    juce::String text() const
    {
        const auto bell = settings();
        return bell.isOn() ? "Emphasis:  " + juce::String (bell.gain > 0.0f ? "+" : "") + juce::String (bell.gain, 1) + " dB at "
                                 + hertz (bell.frequency) + ",  Q " + juce::String (bell.q, 1)
                           : juce::String ("Emphasis is off.  Drag the dot up or down");
    }
    // Also for the title of the sliders, so that one sees what belongs together.
    juce::Colour colour() const { return isTooLoud() ? colours::red : settings().isOn() ? colours::amber : colours::text; }

    void paint (juce::Graphics& g, juce::Rectangle<float> area) const
    {
        const auto bell = settings();
        const bool on = bell.isOn();
        juce::Path line;
        for (float x = area.getX(); x <= area.getRight(); x += 1.0f)
        {
            const float y = toY (area, bell.at (xToHertz (area, x)));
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
        // The dark edge keeps it visible on a bright heatmap.
        g.setColour (colours::surface.withAlpha (on ? 0.7f : 0.4f));
        g.strokePath (line, juce::PathStrokeType (on ? 4.0f : 3.0f));
        g.setColour (colour().withAlpha (on ? 1.0f : 0.45f));
        g.strokePath (line, juce::PathStrokeType (on ? 2.0f : 1.0f));
        const auto place = juce::Rectangle<float> (11.0f, 11.0f).withCentre (dot (area));
        g.setColour (colours::surface);
        g.fillEllipse (place.expanded (2.0f));
        g.setColour (colours::text);
        if (on)
            g.fillEllipse (place);
        else
            g.drawEllipse (place.reduced (1.0f), 2.0f);
    }

    bool isOnDot (juce::Rectangle<float> area, juce::Point<float> mouse) const { return mouse.getDistanceFrom (dot (area)) <= 14.0f; }
    bool isMoving() const { return upwards.slider != nullptr; }
    void start (juce::Rectangle<float> area, juce::Point<float> mouse)
    {
        grabbed = mouse - dot (area);
        sideways.start (frequency);
        upwards.start (gain);
    }
    void move (juce::Rectangle<float> area, juce::Point<float> mouse)
    {
        const auto p = mouse - grabbed;
        sideways.move (xToHertz (area, p.x));
        upwards.move (juce::jlimit (-most, most, most * (area.getCentreY() - p.y) / (area.getHeight() / 2.0f - edge)));
    }
    void stop()
    {
        sideways.stop();
        upwards.stop();
    }
    void switchOff() { set (gain, 0.0); }
    void turnWheel (float up) { set (q, q.getValue() * std::pow (2.0, (double) up)); }

private:
    static constexpr float most = 16.0f, edge = 8.0f;  // of the gain in dB, and the pixels above and below that

    Bell settings() const { return { (float) gain.getValue(), (float) frequency.getValue(), (float) q.getValue() }; }
    static float toY (juce::Rectangle<float> area, float db) { return area.getCentreY() - (area.getHeight() / 2.0f - edge) * db / most; }
    juce::Point<float> dot (juce::Rectangle<float> area) const
    {
        return { hertzToX (area, (float) frequency.getValue()), toY (area, (float) gain.getValue()) };
    }
    static void set (juce::Slider& slider, double value)
    {
        SliderDrag once;
        once.start (slider);
        once.move (value);
        once.stop();
    }

    juce::Slider &frequency, &gain, &q;
    SliderDrag sideways, upwards;
    juce::Point<float> grabbed;
    Bell judged;  // the settings that the warning is about
    float tooLoud = 0.0f;
    int warning = 0;
};

// Top: the typical reduction, the same that Freeze takes. Below: a heatmap of the last 10 seconds, newest at the top.
// The two lines are the limits of the reduction, and can be moved with the mouse. So can the emphasis on the heatmap.
class ReductionPicture final : public juce::Component
{
public:
    ReductionPicture (std::array<Reduction, 2>& r, juce::Slider& lowSlider, juce::Slider& highSlider, EmphasisCurve& e)
        : reductions (r), low (lowSlider), high (highSlider), emphasis (e)
    {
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
        const auto top = curveArea(), bottom = heatArea();
        g.setFont (12.0f);

        for (int db : { 0, 10, 20 })
        {
            const float y = top.getY() + top.getHeight() * (float) db / range;
            g.setColour (colours::grid);
            g.drawHorizontalLine ((int) y, top.getX(), top.getRight());
            g.setColour (colours::quiet);
            g.drawText (db == 0 ? "0 dB" : "-" + juce::String (db), 0, (int) y - 7, margin - 5, 14, juce::Justification::centredRight);
        }
        for (float f : { 30.0f, 100.0f, 300.0f, 1000.0f, 3000.0f, 10000.0f, 20000.0f })
        {
            const float x = toX (f);
            g.setColour (colours::grid);
            g.drawVerticalLine ((int) x, top.getY(), top.getBottom());
            g.setColour (colours::quiet);
            g.drawText (f < 1000.0f ? juce::String ((int) f) : juce::String ((int) f / 1000) + "k",
                        (int) x - 20, (int) bottom.getBottom() + 3, 40, 14, juce::Justification::centred);
        }

        juce::Path line;
        for (int c = 0; c < columns; ++c)
        {
            const float x = top.getX() + top.getWidth() * ((float) c + 0.5f) / columns;
            const float y = top.getY() + top.getHeight() * juce::jmin (1.0f, curve[(size_t) c] / range);
            c == 0 ? line.startNewSubPath (x, y) : line.lineTo (x, y);
        }
        auto fill = line;
        fill.lineTo (top.getTopRight());
        fill.lineTo (top.getTopLeft());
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
                const float x = top.getX() + top.getWidth() * ((float) c + 0.5f) / columns;
                const float y = top.getY() + top.getHeight() * juce::jmin (1.0f, approximation[(size_t) c] / range);
                c == 0 ? dips.startNewSubPath (x, y) : dips.lineTo (x, y);
            }
            g.setColour (colours::text);
            g.strokePath (dips, juce::PathStrokeType (1.2f));
            for (float f : dots)
            {
                const auto c = (size_t) juce::jlimit (0, columns - 1, (int) ((toX (f) - top.getX()) / top.getWidth() * columns));
                const float y = top.getY() + top.getHeight() * juce::jmin (1.0f, approximation[c] / range);
                g.fillEllipse (juce::Rectangle<float> (5.0f, 5.0f).withCentre ({ toX (f), y }));
            }
        }

        // The picture is a ring: the newest row is just above "next".
        const int x = (int) bottom.getX(), w = (int) bottom.getWidth(), y = (int) bottom.getY(), h = (int) bottom.getHeight();
        const int split = h * (times - next) / times;
        g.drawImage (heat, x, y, w, split, 0, next, columns, times - next);
        if (next > 0)
            g.drawImage (heat, x, y + split, w, h - split, 0, 0, columns, next);
        g.setColour (colours::quiet);
        g.drawText ("now", 0, y, margin - 5, 14, juce::Justification::centredRight);
        g.drawText ("10 s", 0, y + h - 14, margin - 5, 14, juce::Justification::centredRight);

        const auto both = top.getUnion (bottom);
        const float lowX = toX ((float) low.getValue()), highX = toX ((float) high.getValue());
        g.setColour (juce::Colour (0xff000000).withAlpha (0.6f));
        g.fillRect (both.withRight (lowX));
        g.fillRect (both.withLeft (highX));
        const float middle = top.getBottom() + 2.0f;
        drawHandle (g, lowX, both.getY(), both.getBottom(), middle, 26.0f);
        drawHandle (g, highX, both.getY(), both.getBottom(), middle, 26.0f);
        emphasis.paint (g, bottom);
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
        if (hover >= 0.0f && drag.slider == nullptr && ! overDot && ! emphasis.isMoving())
        {
            g.setColour (colours::text.withAlpha (0.4f));
            g.drawVerticalLine ((int) hover, both.getY(), both.getBottom());
        }
    }

    void mouseMove (const juce::MouseEvent& e) override
    {
        const auto area = curveArea();
        hover = e.position.x >= area.getX() && e.position.x <= area.getRight() ? e.position.x : -1.0f;
        overDot = emphasis.isOnDot (heatArea(), e.position);
        setMouseCursor (overDot                          ? juce::MouseCursor::PointingHandCursor
                        : near (e.position.x) != nullptr ? juce::MouseCursor::LeftRightResizeCursor
                                                         : juce::MouseCursor::NormalCursor);
    }
    void mouseExit (const juce::MouseEvent&) override
    {
        hover = -1.0f;
        overDot = false;
    }
    void mouseDown (const juce::MouseEvent& e) override
    {
        if (emphasis.isOnDot (heatArea(), e.position))
            emphasis.start (heatArea(), e.position);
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
        if (emphasis.isOnDot (heatArea(), e.position))
            emphasis.switchOff();
        else if (auto* s = near (e.position.x))
        {
            drag.start (*s);
            drag.move (s == &low ? lowest : highest);
            drag.stop();
        }
    }
    void mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override
    {
        if (heatArea().contains (e.position))
            emphasis.turnWheel (wheel.isReversed ? -wheel.deltaY : wheel.deltaY);
    }

private:
    static constexpr int columns = 960, times = 150, margin = 42;
    static constexpr float range = 30.0f, lowest = lowestHertz, highest = highestHertz;

    juce::Rectangle<float> plotArea() const
    {
        return getLocalBounds().withTrimmedLeft (margin).withTrimmedRight (14).withTrimmedTop (26).withTrimmedBottom (20).toFloat();
    }
    juce::Rectangle<float> curveArea() const { return plotArea().withTrimmedBottom (plotArea().getHeight() * 0.6f); }
    juce::Rectangle<float> heatArea() const { return plotArea().withTrimmedTop (plotArea().getHeight() * 0.4f + 4.0f); }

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
        juce::String title = frozen ? (approximation.empty() ? "Reduction, frozen" : dipsTitle) : "Reduction, typical of the last 3 seconds";
        if (overDot || emphasis.isMoving())
            title = emphasis.text();
        else if (hover >= 0.0f)
        {
            const float f = toFrequency (hover);
            const auto c = (size_t) juce::jlimit (0, columns - 1, (int) ((hover - curveArea().getX()) / curveArea().getWidth() * columns));
            title = hertz (f) + ":  typical -" + juce::String (curve[c], 1) + " dB,  now -" + juce::String (newest[c], 1) + " dB";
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
        for (int b = 0; b < Reduction::bins; ++b)
            now[(size_t) b] *= strength * partInRange ((float) b * 48000.0f / 2048.0f, (float) low.getValue(), (float) high.getValue());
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
    bool frozen = false, overDot = false;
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
