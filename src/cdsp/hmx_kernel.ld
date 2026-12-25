/* Linker script for Hexagon v75 HMX kernel injected into cdsp_sm8650.mbn's
 * zeroed 320 KB gap (0x87020000 .. 0x8706ffff).
 * _orig_flops is Valve's original FLOPS benchmark handler at 0x87003850.
 */
_orig_flops = 0x87003850;

SECTIONS {
    . = 0x87020000;
    .text : {
        *(.text.entry)
        *(.text*)
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        *(.bss*)
        *(COMMON)
    }
}
