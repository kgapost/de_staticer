// Writes dips as a preset for FabFilter Pro-Q 4. Its presets are text files with every setting.
#pragma once
#include "Dips.h"
#include <juce_core/juce_core.h>

namespace ProQ
{
constexpr int bands = 24;

inline juce::File folder()
{
    return juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("FabFilter/Presets/Pro-Q 4");
}

inline juce::String preset (const std::vector<Dip>& dips)
{
    juce::String text = "[Preset]\nSignature=FQ4p\nVersion=4\nAuthor=De-Staticer\n\n[Parameters]\n";
    for (int i = 0; i < bands; ++i)
    {
        const bool used = i < (int) dips.size();
        const Dip d = used ? dips[(size_t) i] : Dip { 1000.0f, 0.0f, 1.0f };
        const juce::String band = "Band " + juce::String (i + 1) + " ";
        const auto add = [&] (const char* name, const juce::String& value) { text << band << name << "=" << value << "\n"; };
        add ("Used", used ? "1" : "0");
        add ("Enabled", "1");
        add ("Frequency", juce::String (std::log2 ((double) d.frequency), 9));
        add ("Gain", used ? juce::String ((double) d.gain, 6) : "0");
        add ("Q", juce::String (std::log ((double) d.q / 0.025) / std::log (1600.0), 9));  // 0 to 1 is 0.025 to 40
        for (const char* rest : { "Shape=0", "Slope=2", "Stereo Placement=2", "Speakers=1", "Dynamic Range=0", "Dynamics Enabled=1",
                                  "Dynamics Auto=1", "Threshold=0.666666686534882", "Attack=50", "Release=50", "External Side Chain=0",
                                  "Side Chain Filtering=0", "Side Chain Low Frequency=3.32192802429199",
                                  "Side Chain High Frequency=14.287712097168", "Side Chain Audition=0", "Spectral Enabled=0",
                                  "Spectral Density=50", "Solo=0" })
            text << band << rest << "\n";
    }
    for (const char* rest : { "Processing Mode=0", "Processing Resolution=1", "Character=0", "Gain Scale=1", "Output Level=0",
                              "Output Pan=0", "Output Pan Mode=0", "Bypass=0", "Output Invert Phase=0", "Auto Gain=0",
                              "Analyzer Show Pre-Processing=1", "Analyzer Show Post-Processing=1", "Analyzer Show External Spectrum=0",
                              "Analyzer External Spectrum=-1", "Analyzer Range=1", "Analyzer Resolution=2", "Analyzer Speed=2",
                              "Analyzer Tilt=3", "Analyzer Freeze=0", "Analyzer Show Collisions=1", "Spectrum Grab=1",
                              "Display Range=3", "Receive Midi=0", "Solo Gain=0" })
        text << rest << "\n";
    return text;
}

// Returns the new file, or nothing if it could not be written. Never replaces a file.
inline juce::File save (const std::vector<Dip>& dips, const juce::String& track)
{
    if (! folder().isDirectory())
        return {};
    const auto name = juce::File::createLegalFileName ((track.isEmpty() ? juce::String ("De-Static") : track) + " "
                                                       + juce::Time::getCurrentTime().formatted ("%Y-%m-%d %H.%M"));
    const auto place = folder().getChildFile ("De-Staticer");
    const auto file = place.getChildFile (name + ".ffp").getNonexistentSibling();
    return place.createDirectory().wasOk() && file.replaceWithText (preset (dips), false, false, "\n") ? file : juce::File();
}
}
