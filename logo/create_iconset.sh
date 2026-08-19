#!/bin/zsh

mkdir isoglyph.iconset

sips -z 16 16       isoglyph.png --out isoglyph.iconset/icon_16x16.png
sips -z 32 32       isoglyph.png --out isoglyph.iconset/icon_16x16@2x.png
sips -z 32 32       isoglyph.png --out isoglyph.iconset/icon_32x32.png
sips -z 64 64       isoglyph.png --out isoglyph.iconset/icon_32x32@2x.png
sips -z 128 128     isoglyph.png --out isoglyph.iconset/icon_128x128.png
sips -z 256 256     isoglyph.png --out isoglyph.iconset/icon_128x128@2x.png
sips -z 256 256     isoglyph.png --out isoglyph.iconset/icon_256x256.png
sips -z 512 512     isoglyph.png --out isoglyph.iconset/icon_256x256@2x.png
sips -z 512 512     isoglyph.png --out isoglyph.iconset/icon_512x512.png
sips -z 1024 1024   isoglyph.png --out isoglyph.iconset/icon_512x512@2x.png

iconutil -c icns isoglyph.iconset -o isoglyph.icns