#!/usr/bin/env bash

chmod +x /opt/audio-system/bin/probe_channels.py
ffmpeg -f alsa -ac 4 -channels 4 -sample_fmt s32 -ar 48000 -i hw:UMC404HD,0 -t 10 -c:a flac /tmp/test_4ch.flac
/opt/audio-system/bin/probe_channels.py /tmp/test_4ch.flac

