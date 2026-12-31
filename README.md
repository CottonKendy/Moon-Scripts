# Moon scripts for Siril

Two free Python scripts for [Siril](https://siril.org) 1.4 or newer.

| Script | Version | What it does |
|---|---|---|
| [Moon_AltAz_Stacker_beta.py](scripts/Moon_AltAz_Stacker_beta.py) | 1.3 beta | Stacks Moon stills from an alt-az mount without rotation smear |
| [Moon_Mineral_Colour.py](scripts/Moon_Mineral_Colour.py) | 0.5 | Brings out the Moon's mineral colours without colour fringes |

To download a script, open it above and click **Download raw file**.

## Moon Alt-Az Stacker

| Lined up by shifting only | With the script, same 39 frames |
|---|---|
| ![Smeared stack](images/stack-before.jpg) | ![Sharp stack](images/stack-after.jpg) |

On an alt-az mount the Moon turns in the frame. The script measures each frame's angle from the lunar surface, then corrects the rotation, the shift and the small wobble from the air. Your original files are only read, never changed.

- Reads FITS, TIFF and camera raw (CR2, CR3, NEF, ARW, DNG and others)
- Scores each frame's sharpness from 0 to 100, so you can use all frames or only the best
- Optional darks, flats and "sharpest patches"
- Lines up two pictures, even from different nights, as 16-bit TIFF layers for GIMP or Photoshop
- Earthshine mode (experimental, tested on simulated frames only)

![Stacker window](images/stacker-window.png)

## Moon Mineral Colour

| Plain saturation | Mineral colour, strength 12 |
|---|---|
| ![Plain saturation](images/mineral-before.jpg) | ![Mineral colour](images/mineral-after.jpg) |

Takes colour fringes out first, then boosts the colour that is left. The brightness of every pixel stays the same. Run it after stacking and sharpening, before stretching or saturation.

![Mineral colour window](images/mineral-window.png)

## Install

1. Download both scripts into a folder of your own, not Siril's built-in scripts folder.
2. In Siril, open **Preferences** (Ctrl+P) and choose **Scripts**.
3. Add your folder on a new line, click the **Refresh** icon, then **Apply**.
4. Start the scripts from Siril's **Scripts** menu.

The first run needs an internet connection, because Siril downloads the Python packages the scripts use. On Linux, the windows also need tkinter (often the `python3-tk` package).

## Use

1. Shoot the whole Moon with some sky around it, without overexposing the surface.
2. In the stacker, add your folder, press **Analyse**, choose your frames, then press **Stack**.
3. Sharpen the stack with wavelets or the tool you like.
4. Run Moon Mineral Colour. Start at strength 12 and smoothness 6, then press **Apply**.

Without the window, from Siril's command line:

```
pyscript Moon_AltAz_Stacker_beta.py "D:/Moon/lights" -best=75
pyscript Moon_AltAz_Stacker_beta.py "D:/one.fit" "D:/two.fit" -lineup
pyscript Moon_Mineral_Colour.py -strength=12 -smooth=6
```

All options are listed at the top of each script.

## Known limits

- The Moon's edge has to be visible, so close-ups and mosaics don't work yet. Video (SER, AVI) isn't supported.
- On simulated phases, stacking worked down to about 5% lit and mineral colour down to about 25%. Real partial phases still need testing.
- Darks and flats were tested with simulated dust only.
- Tested on Windows with Siril 1.4.6. Not yet tested on macOS.

Neither script contains an AI model. They only do ordinary maths on your own pixels.

The before and after pictures were made with earlier versions of the scripts.

## Problems

Open an issue with the message from Siril's console, your Siril version and your camera model.

## License

[GNU GPL v3](LICENSE). This is an independent project, not made by the Siril team. The web page's font, Hanken Grotesk, is under the [SIL Open Font License](fonts/OFL.txt).
