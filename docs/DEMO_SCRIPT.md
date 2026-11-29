# Demo video (≤10 MB, MP4/MOV/MKV)

Aim for **75–90 seconds**. Record the deployed app full screen with voice.

| Time | On screen | Say |
|---|---|---|
| 0:00 | App header | "In Côte d'Ivoire's public clinics, 75% of stock-outs happened while a clinic within 100 km had the same product sitting unused. That's waste and shortage at the same time. This is ShelfLife." |
| 0:12 | The problem tab: bar chart | "This is real USAID data: 156 clinics, almost four years of monthly stock reports. Orange is stock-outs that nearby surplus could have fixed." |
| 0:25 | Transfer plan tab: map | "Every month ShelfLife forecasts each clinic's demand, finds who's running short and who's holding too much, then plans the shortest transfers. Red clinics need stock, orange ones have spare." |
| 0:40 | Switch language to Français, scroll the instruction list | "Each transfer becomes one line a district pharmacist can forward on WhatsApp, in French, because that's the language they work in." |
| 0:52 | Forecast accuracy tab | "Our forecast beats the system's current rule by 13% on months it never saw." |
| 1:02 | Impact tab | "We replayed 2019 on real records. Our plan prevents 341 stock-out months, and donor clinics always keep 9 months of stock. 87% of what we moved was stock nobody needed where it was." |
| 1:15 | Back to the map | "Same data every health system already collects. Medicines, vaccines, lab supplies. ShelfLife: move medicine before it expires." |

## Getting under 10 MB
For a 90-second clip, keep the total bitrate under about 0.85 Mbit/s:

```bash
ffmpeg -i raw_recording.mp4 -vf "scale=1280:-2,fps=24" -c:v libx264 -preset veryfast -b:v 700k -maxrate 800k -bufsize 1600k \
       -c:a aac -b:a 64k -movflags +faststart shelflife_demo.mp4
```

Check the size with `ls -lh shelflife_demo.mp4`. If it's still over 10 MB, lower `-b:v` to 550k. On a phone, a free app like "Video Compressor" set to 720p also works.
