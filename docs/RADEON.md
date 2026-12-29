# Radeon cards

[README](../README.md) | [Getting started](../README.md#start-here)

Qwen4-35B-A3B, NemoChonk and Muse Glimmer 1.5 30B, in one `ds4-server`. **None of these cards has run it yet**: the programs are
compiled, and checked without a card (kernels on the processor, disassembled code, the real programs on a made up runtime). That says
which kernels are launched and how much memory is taken. It does not say that a card computes well, nor how fast.

| Card | Memory | `ROCM_ARCH` | Products of matrices |
|---|---|---|---|
| RX 6600, 6650 | 8 GB | `gfx1032` | our own kernels |
| RX 6700, 6750 | 10, 12 GB | `gfx1031` | our own kernels |
| RX 6800 to 6950 | 16 GB | `gfx1030` | rocBLAS |
| RX 7600, 7600 XT | 8, 16 GB | `gfx1102` | rocBLAS |
| RX 7700, 7800 | 12, 16 GB | `gfx1101` | rocBLAS |
| RX 7900 | 16, 20, 24 GB | `gfx1100` | rocBLAS |
| RX 9060 | 8, 16 GB | `gfx1200` | rocBLAS |
| RX 9070 | 16 GB | `gfx1201` | rocBLAS |

`rocminfo` gives the name of the chip. Another one is refused, by `make`, by the launchers and by the programs, with the reason.
Strix Halo (`gfx1151`) has [its own build](STRIX_HALO.md).

## Build and run

```sh
make -j8 radeon ROCM_ARCH=gfx1031      # ds4, ds4-server, ds4-bench for this chip
scripts/serve-qwen4-auto.sh  <Qwen4 model, first file>
scripts/serve-auto.sh        <NemoChonk model, or the folder with both>
scripts/serve-glimmer-radeon.sh
```

ROCm 7.2 with its development files is needed to build. The packages of rocBLAS have no file for `gfx1031` and `gfx1032`, and
those of hipBLASLt none for any RDNA2 chip. So the programs for these two chips are linked with HIP alone
(`rocm/ds4_amd_products.cuh`), and no program of `make radeon` calls hipBLASLt; the libraries of rocBLAS load it, though, so it has
to be installed beside them. `ROCM_PRODUCTS=own` builds without rocBLAS for the other chips too.

## Settings

The launchers read the free memory from the kernel driver. The settings are those of a GeForce with as much memory; 10 and 20 GB have
their own.

| Memory | Qwen4 | NemoChonk | Glimmer |
|---|---|---|---|
| 8 GB | context 16384 | IQ2_XXS, 2.4 GiB of experts on the card | refused |
| 10 GB | context 32768 | IQ2_XXS, 4.4 GiB | refused |
| 12 GB | context 32768 | IQ2_XXS, 6.4 GiB | version for 12 GB |
| 16 GB | context 32768 | IQ2_S, 9.1 GiB | version for 16 GB |

**What stays free.** Qwen4 leaves at least 512 MiB of a Radeon free at the worst moment, where a GeForce keeps 490
beside a cache of experts and 96 beside all of them: how much the driver takes by itself is not known yet. On small cards 128 MiB more of
the experts are then in RAM, and the launcher counts them. `DS4_QWEN4_SPARE_MIB=n` sets another reserve (512 on a Radeon, 384 on a
GeForce, counted before the scratch of the prompts). With experts in RAM, 256 MiB of RAM are
left to the system beside a card, 2 GiB on a processor with graphics.

**The bus.** An RX 6600 or 7600 has 8 lanes, and an old slot halves them again. `scripts/card.sh` reads the rate from the driver; when it
says nothing, these two chips count for 16 GB/s. Below 20 GB/s, NemoChonk computes half of the experts missing in a layer on the
processor (`DS4_M5_CPU_EXPERTS`, up to 8 threads, AVX2 needed) while the bus brings the others. That gave 21 % on a GeForce with 8 GB
behind half its bus. It is supposed to help here too, and not measured. The sums are rounded in another order, so the
texts can differ; `DS4_M5_CPU_EXPERTS=0` puts it off. Qwen4 has no such choice.

## A way out for RX 6600 and 6700

If a program for `gfx1031` or `gfx1032` does not work, ROCm can be told that the card is a `gfx1030`, whose instructions are the same:

```sh
make -j8 radeon ROCM_ARCH=gfx1030
HSA_OVERRIDE_GFX_VERSION=10.3.0 scripts/serve-qwen4-auto.sh <model>
```

AMD does not support this and it was not tried. Nothing here sets that variable; the launchers say it when they find it.
