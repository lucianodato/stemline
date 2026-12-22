#pragma once

#include <algorithm>
#include <cmath>

namespace stemline
{
/** Resolves the cool-blue play-position anchor from host transport reports.

    The anchor marks where playback starts/resumes. While stopped, a host that
    reports its parked cursor (REAPER does through the VST3 playhead) keeps the
    anchor exact. When transport starts, the first poll arrives one UI frame
    later and its position has already advanced into the run. A new run must
    therefore not overwrite a recently parked/seek-confirmed anchor just
    because the first moving report is slightly ahead of it.

    If the host does not report a parked cursor, or starts a run materially
    away from the confirmed anchor (for example an action that plays from a
    selection), the anchor falls back to the first observed run position.
    Starts outside the clip intentionally have no in-clip anchor.
*/
struct PlaybackAnchorState
{
    struct Inputs
    {
        float hostFraction = -1.0f;
        bool hostFresh = false;
        bool hostPlaying = false;
        bool hostReported = false;
        bool scrubbing = false;
        bool localPlaybackPending = false;
        double durationSeconds = 0.0;
    };

    /** Maximum first-poll advance treated as startup latency rather than a
        different playback-start position. The editor polls at 30 Hz; 0.5 s
        covers delayed UI frames while staying well below normal clip spans.
    */
    static constexpr double startupGraceSeconds = 0.5;

    bool hasAnchor = false;
    bool anchorConfirmedAtRest = false;
    bool sawHostPositionThisRun = false;
    bool wasHostTransportActive = false;
    bool hostRunStartedOutsideClip = false;
    float anchorFraction = 0.0f;

    void reset() noexcept
    {
        hasAnchor = false;
        anchorConfirmedAtRest = false;
        sawHostPositionThisRun = false;
        wasHostTransportActive = false;
        hostRunStartedOutsideClip = false;
        anchorFraction = 0.0f;
    }

    /** Marks an exact anchor chosen by an in-plugin seek/scrub. It stays exact
        across the first late playback poll just like a parked DAW cursor.
    */
    void noteSeekAnchor (float fraction) noexcept
    {
        if (! std::isfinite (fraction) || fraction < 0.0f || fraction > 1.0f)
            return;
        hasAnchor = true;
        anchorConfirmedAtRest = true;
        anchorFraction = fraction;
    }

    void update (const Inputs& in) noexcept
    {
        const auto hostFresh = in.hostFresh && in.hostFraction >= 0.0f && std::isfinite (in.hostFraction);
        const auto hostPlaying = in.hostPlaying;
        const auto duration = in.durationSeconds > 0.0 && std::isfinite (in.durationSeconds)
                                  ? in.durationSeconds
                                  : 0.0;
        const auto newTransportRun = hostPlaying && ! wasHostTransportActive;

        // A host run that starts before/after the clip has no in-clip anchor.
        // Do not invent one when it later travels through the clip: the DAW's
        // play position started outside the stem bounds.
        if (newTransportRun)
        {
            const auto startedOutsideThroughHost = ! hostFresh && ! in.scrubbing && ! in.localPlaybackPending;
            hostRunStartedOutsideClip = startedOutsideThroughHost;
            if (startedOutsideThroughHost)
            {
                hasAnchor = false;
                anchorConfirmedAtRest = false;
            }
        }

        if (hostPlaying)
        {
            if (hostFresh && ! sawHostPositionThisRun)
            {
                sawHostPositionThisRun = true;
                if (! in.scrubbing && ! in.localPlaybackPending && ! hostRunStartedOutsideClip)
                {
                    auto keepConfirmedAnchor = false;
                    if (hasAnchor && anchorConfirmedAtRest)
                    {
                        const auto deltaSeconds = duration > 0.0
                            ? std::abs (static_cast<double> (in.hostFraction) - static_cast<double> (anchorFraction)) * duration
                            : 0.0;
                        // The first poll after pressing Play is always slightly
                        // ahead of the parked edit cursor. Keep the exact parked
                        // anchor through that startup advance instead of moving
                        // the blue head into the clip.
                        keepConfirmedAnchor = deltaSeconds <= startupGraceSeconds;
                    }
                    if (! keepConfirmedAnchor)
                    {
                        hasAnchor = true;
                        anchorConfirmedAtRest = false;
                        anchorFraction = in.hostFraction;
                    }
                }
            }
        }
        else
        {
            const auto idleForAnchor = ! in.scrubbing && ! in.localPlaybackPending;
            const auto hostReportedParkedCursor = hostFresh && idleForAnchor;
            const auto hostReportedOutsideWhileParked = in.hostReported && ! hostFresh && idleForAnchor;
            sawHostPositionThisRun = false;
            if (hostReportedParkedCursor)
            {
                // The host keeps reporting a stopped/paused cursor. Trust it
                // as the exact current play position and remember that it is a
                // confirmed resting anchor for the next transport run.
                hasAnchor = true;
                anchorConfirmedAtRest = true;
                anchorFraction = in.hostFraction;
            }
            else if (hostReportedOutsideWhileParked)
            {
                // Explicitly parked outside [0, duration]: hide the stale
                // in-clip anchor rather than pointing at a stem position.
                hasAnchor = false;
                anchorConfirmedAtRest = false;
            }
        }
        wasHostTransportActive = hostPlaying;
    }
};
} // namespace stemline
