// In Reaper: puts an equalizer with the dips right behind this plugin, in the same track or take.
#pragma once
#include "Dips.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

JUCE_BEGIN_IGNORE_WARNINGS_GCC_LIKE ("-Wshadow-field-in-constructor", "-Wnon-virtual-dtor", "-Wzero-as-null-pointer-constant")
JUCE_BEGIN_IGNORE_WARNINGS_MSVC (5204)
#include <pluginterfaces/base/ftypes.h>
#include <pluginterfaces/base/funknown.h>
#include <pluginterfaces/vst/ivsthostapplication.h>

namespace reaper
{
using namespace Steinberg;

class IReaperHostApplication : public FUnknown
{
public:
    virtual void* PLUGIN_API getReaperApi (CStringA name) = 0;
    virtual void* PLUGIN_API getReaperParent (uint32 kind) = 0;  // 1: track, 2: take, 3: project
    virtual void* PLUGIN_API reaperExtended (uint32 call, void* a, void* b, void* c) = 0;
    static const FUID iid;
};
DECLARE_CLASS_IID (IReaperHostApplication, 0x79655E36, 0x77EE4267, 0xA573FEF7, 0x4912C27C)
DEF_CLASS_IID (IReaperHostApplication)
}
JUCE_END_IGNORE_WARNINGS_MSVC
JUCE_END_IGNORE_WARNINGS_GCC_LIKE

class Reaper final : public juce::VST3ClientExtensions
{
public:
    enum class Equalizer { proQ, reaEQ };

    ~Reaper() override { leave(); }

    void setIHostApplication (Steinberg::FUnknown* application) override
    {
        leave();
        void* found = nullptr;
        if (application != nullptr && application->queryInterface (reaper::IReaperHostApplication::iid, &found) == Steinberg::kResultOk)
            host = static_cast<reaper::IReaperHostApplication*> (found);
    }

    bool isHere() const { return host != nullptr; }

    // True while add() looks for this plugin: "Delta" then has the text `mark`.
    std::atomic<bool> searching { false };
    static constexpr const char* mark = "This is the one";

    // Also bypasses this plugin. All of it is one undo step. Only for the message thread.
    // ours: the bands of Pro-Q that are from us, one bit for each. Keep it for the next time.
    // Returns nothing if it worked, or else what went wrong.
    juce::String add (Equalizer kind, const std::vector<Dip>& dips, int& ours)
    {
        Chain chain;
        if (! open (chain))
            return "This version of Reaper is too old for this";
        searching = true;
        const int self = findSelf (chain);
        searching = false;
        if (self < 0)
            return "Works only in the normal effects of a track or an item";

        const auto begin = get<void (*) (void*)> ("Undo_BeginBlock2");
        const auto end = get<void (*) (void*, const char*, int)> ("Undo_EndBlock2");
        void* const project = host->getReaperParent (3);
        if (begin != nullptr && end != nullptr)
            begin (project);
        const auto problem = place (chain, self + 1, kind, dips, ours);
        if (problem.isEmpty())
            chain.setParam (chain.owner, self, paramsOf (chain, self)["Bypass"], 1.0);
        if (begin != nullptr && end != nullptr)
            end (project, "De-Staticer: dips to equalizer", -1);
        return problem;
    }

private:
    // Reaper has the same functions for the effects of a track and of a take.
    struct Chain
    {
        void* owner = nullptr;
        bool take = false;
        int (*count) (void*) = nullptr;
        int (*numParams) (void*, int) = nullptr;
        bool (*paramName) (void*, int, int, char*, int) = nullptr;
        bool (*paramText) (void*, int, int, char*, int) = nullptr;
        bool (*setParam) (void*, int, int, double) = nullptr;
        double (*getParam) (void*, int, int) = nullptr;
        bool (*getConfig) (void*, int, const char*, char*, int) = nullptr;
        bool (*setConfig) (void*, int, const char*, const char*) = nullptr;
        void (*setEnabled) (void*, int, bool) = nullptr;
        bool (*remove) (void*, int) = nullptr;
        void* add = nullptr;

        int insert (const char* name, int position) const
        {
            const int where = -1000 - position;
            return take ? reinterpret_cast<int (*) (void*, const char*, int)> (add) (owner, name, where)
                        : reinterpret_cast<int (*) (void*, const char*, bool, int)> (add) (owner, name, false, where);
        }
        juce::String name (int fx, int param) const
        {
            char text[256] {};
            return paramName (owner, fx, param, text, sizeof text) ? juce::String::fromUTF8 (text) : juce::String();
        }
        juce::String config (int fx, const juce::String& key) const
        {
            char text[256] {};
            return getConfig (owner, fx, key.toRawUTF8(), text, sizeof text) ? juce::String::fromUTF8 (text) : juce::String();
        }
    };

    template <typename Function>
    Function get (const juce::String& name) const { return reinterpret_cast<Function> (host->getReaperApi (name.toRawUTF8())); }

    bool open (Chain& c) const
    {
        if (host == nullptr)
            return false;
        c.owner = host->getReaperParent (2);
        c.take = c.owner != nullptr;
        if (! c.take)
            c.owner = host->getReaperParent (1);
        const juce::String start = c.take ? "TakeFX_" : "TrackFX_";
        const auto load = [&] (auto& function, const char* name)
        {
            function = get<std::remove_reference_t<decltype (function)>> (start + name);
            return function != nullptr;
        };
        return c.owner != nullptr && load (c.count, "GetCount") && load (c.numParams, "GetNumParams")
            && load (c.paramName, "GetParamName") && load (c.paramText, "GetFormattedParamValue")
            && load (c.setParam, "SetParamNormalized") && load (c.getParam, "GetParamNormalized")
            && load (c.getConfig, "GetNamedConfigParm")
            && load (c.setConfig, "SetNamedConfigParm") && load (c.setEnabled, "SetEnabled")
            && load (c.remove, "Delete") && load (c.add, "AddByName");
    }

    static int findSelf (const Chain& c)
    {
        for (int fx = 0; fx < c.count (c.owner); ++fx)
            for (int p = 0; p < juce::jmin (12, c.numParams (c.owner, fx)); ++p)
            {
                char text[256] {};
                if (c.paramText (c.owner, fx, p, text, sizeof text) && juce::String::fromUTF8 (text).contains (mark))
                    return fx;
            }
        return -1;
    }

    // Uses the equalizer from last time if it is still there, so pressing again does not cut twice.
    static juce::String place (const Chain& c, int position, Equalizer kind, const std::vector<Dip>& dips, int& ours)
    {
        const juce::String start = "De-Static EQ", product = kind == Equalizer::proQ ? "Pro-Q 4" : "ReaEQ";
        const juce::String title = start + " (" + product + ")";
        int fx = -1;
        std::vector<int> others;
        for (int i = position; i < c.count (c.owner); ++i)
        {
            const auto name = c.config (i, "renamed_name");
            if (! name.startsWith (start))
                break;
            if (name == title && fx < 0)
                fx = i;
            else
                others.push_back (i);
        }
        const bool added = fx < 0;
        if (added)
        {
            fx = c.insert (kind == Equalizer::proQ ? "VST3:Pro-Q 4" : "ReaEQ", position);
            if (fx < 0)
                return "Reaper did not find " + product;
            for (auto& other : others)
                ++other;  // the new one is in front of them
            if (kind == Equalizer::proQ)
                ours = 0;
        }
        if (! (kind == Equalizer::proQ ? setProQ (c, fx, dips, ours) : setReaEQ (c, fx, dips, added)))
        {
            if (added)
                c.remove (c.owner, fx);
            return "Could not set the bands of " + product;
        }
        c.setConfig (c.owner, fx, "renamed_name", title.toRawUTF8());
        c.setEnabled (c.owner, fx, true);
        for (int other : others)
            c.setEnabled (c.owner, other, false);
        return {};
    }

    static std::map<juce::String, int> paramsOf (const Chain& c, int fx)
    {
        std::map<juce::String, int> params;
        for (int p = 0; p < c.numParams (c.owner, fx); ++p)
            params.emplace (c.name (fx, p), p);
        return params;
    }

    // You can add your own bands to the equalizers, and they stay.
    static bool setProQ (const Chain& c, int fx, std::vector<Dip> dips, int& ours)
    {
        const auto params = paramsOf (c, fx);
        bool good = true;
        const auto set = [&] (int band, const char* name, double value)
        {
            const auto p = params.find ("Band " + juce::String (band + 1) + " " + name);
            good = good && p != params.end() && c.setParam (c.owner, fx, p->second, juce::jlimit (0.0, 1.0, value));
        };
        std::vector<int> free;
        for (int i = 0; i < 24; ++i)
            if (const auto p = params.find ("Band " + juce::String (i + 1) + " Used"); p != params.end())
                if ((ours >> i & 1) != 0 || c.getParam (c.owner, fx, p->second) < 0.5)
                    free.push_back (i);
        if (free.empty())
            return false;
        if (dips.size() > free.size())  // too many own bands: leave out the smallest dips
        {
            std::sort (dips.begin(), dips.end(), [] (const Dip& x, const Dip& y) { return x.gain < y.gain; });
            dips.resize (free.size());
            std::sort (dips.begin(), dips.end(), [] (const Dip& x, const Dip& y) { return x.frequency < y.frequency; });
        }
        const int before = std::exchange (ours, 0);
        for (size_t n = 0; n < free.size(); ++n)
        {
            const int i = free[n];
            if (n >= dips.size())
            {
                if ((before >> i & 1) != 0)
                    set (i, "Used", 0.0);
                continue;
            }
            ours |= 1 << i;
            const auto& d = dips[n];
            set (i, "Used", 1.0);
            set (i, "Enabled", 1.0);
            set (i, "Shape", 0.0);  // bell
            set (i, "Frequency", std::log ((double) d.frequency / 10.0) / std::log (3000.0));  // 10 to 30000 Hz
            set (i, "Gain", ((double) d.gain + 30.0) / 60.0);
            set (i, "Q", std::log ((double) d.q / 0.025) / std::log (1600.0));  // 0.025 to 40
        }
        return good;
    }

    static bool setReaEQ (const Chain& c, int fx, const std::vector<Dip>& dips, bool added)
    {
        constexpr int ours = 4;  // as many as findDips() finds
        bool good = true;
        // These work, but Reaper returns false for them, so look at the result.
        const auto change = [&] (const juce::String& key, const char* value)
        {
            c.setConfig (c.owner, fx, key.toRawUTF8(), value);
            good = good && c.config (fx, key) == value;
        };
        for (int i = 0; i < 64 && c.config (fx, "BANDTYPE" + juce::String (i)).isNotEmpty(); ++i)
            if (added || i < ours)
                change ("BANDENABLED" + juce::String (i), i < (int) dips.size() ? "1" : "0");
        for (int i = 0; i < (int) dips.size(); ++i)
            change ("BANDTYPE" + juce::String (i), "8");  // bell

        const auto params = paramsOf (c, fx);  // not earlier: the names depend on the types
        const auto set = [&] (int band, const char* name, double value)
        {
            const auto p = params.find (name + juce::String ("-Band ") + juce::String (band + 1));
            good = good && p != params.end() && c.setParam (c.owner, fx, p->second, juce::jlimit (0.0, 1.0, value));
        };
        for (int i = 0; i < (int) dips.size(); ++i)
        {
            const auto& d = dips[(size_t) i];
            const double q = (double) d.q / std::sqrt (2.0);  // Pro-Q counts Q differently
            const double octaves = 2.0 * std::asinh (0.5 / q) / std::log (2.0);
            set (i, "Freq", std::log (((double) d.frequency - 20.0) / 23980.0 * 400.0 + 1.0) / std::log (401.0));  // 20 to 24000 Hz
            set (i, "Gain", std::pow (10.0, (double) d.gain / 20.0) / 2.0);
            set (i, "BW", octaves / 4.0);
        }
        return good;
    }

    void leave()
    {
        if (host != nullptr)
            std::exchange (host, nullptr)->release();
    }

    reaper::IReaperHostApplication* host = nullptr;
};
