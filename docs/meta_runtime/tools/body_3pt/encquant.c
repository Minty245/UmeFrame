#include <stdint.h>
#include <stddef.h>
void quant_enc_u8(const int64_t* acc, int64_t npix, const int32_t* bias, const uint16_t* exp, const uint16_t* scale12, uint8_t* out){
  for(int64_t p=0;p<npix;p++){
    for(int c=0;c<32;c++){
      uint64_t rax = (uint64_t)(acc[p*32+c] + (int64_t)bias[c]);
      int neg = (rax >> 63) != 0;
      uint64_t rdx = rax << (exp[c] & 63);
      uint64_t rax_shift = rdx >> 33;
      int ovf = neg ? (rax_shift >= 0x7fffffffULL) : (rax_shift != 0);
      uint64_t rbx = (rdx & 0x1fff00000ULL) | (neg ? (1ULL<<34) : 0) | (ovf ? (1ULL<<33) : 0);
      uint64_t rsi = 0x7fff80000ULL & rbx;
      uint64_t rax2 = rsi >> 19;
      int16_t rcx16 = (int16_t)(rax2 & 0xffff);
      uint64_t rcx_u = ((uint64_t)(int64_t)rcx16) * (1ULL<<19);
      int64_t rsi_val = (int64_t)rcx_u;
      int64_t rdi2 = ((int64_t)(int16_t)scale12[c]) << 20;
      __int128 prod = (__int128)rdi2 * (__int128)rsi_val;
      __int128 total = 2*prod + ((__int128)8 << 52);
      __int128 res = total >> 52;
      int st;
      if(res < 0) st = 0;
      else if(res > 0xfff) st = 0xfff;
      else st = (int)res;
      out[p*32+c] = (uint8_t)(st >> 4);
    }
  }
}
