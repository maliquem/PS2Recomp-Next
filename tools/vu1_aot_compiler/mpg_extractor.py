#!/usr/bin/env python3
"""
Extrator automático de microprogramas VU1 via streams VIF1 (MPG + MSCAL/MSCALF/MSCNT)
e reconstrutor de CFG com delay slots obrigatórios (branches e E-bit) + propagação
de constantes VI para saltos indiretos (JR / JALR) com suporte a múltiplos callsites.
Gera manifesto JSON indexado por hash determinístico das instruções alcançáveis.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import struct
import sys
from typing import Dict, List, Set, Tuple

UPPER_OP_NAMES = {
    0x00: "ADDx",  0x01: "ADDy",  0x02: "ADDz",  0x03: "ADDw",
    0x04: "SUBx",  0x05: "SUBy",  0x06: "SUBz",  0x07: "SUBw",
    0x08: "MADDx", 0x09: "MADDy", 0x0A: "MADDz", 0x0B: "MADDw",
    0x0C: "MSUBx", 0x0D: "MSUBy", 0x0E: "MSUBz", 0x0F: "MSUBw",
    0x10: "MAXx",  0x11: "MAXy",  0x12: "MAXz",  0x13: "MAXw",
    0x14: "MINIx", 0x15: "MINIy", 0x16: "MINIz", 0x17: "MINIw",
    0x18: "MULx",  0x19: "MULy",  0x1A: "MULz",  0x1B: "MULw",
    0x1C: "MULq",  0x1D: "MAXi",  0x1E: "MULi",  0x1F: "MINIi",
    0x20: "ADDq",  0x21: "MADDq", 0x22: "ADDi",  0x23: "MADDi",
    0x24: "SUBq",  0x25: "MSUBq", 0x26: "SUBi",  0x27: "MSUBi",
    0x28: "ADD",   0x29: "MADD",  0x2A: "MUL",   0x2B: "MAX",
    0x2C: "SUB",   0x2D: "MSUB",  0x2E: "OPMSUB", 0x2F: "MINI",
}

# Tamanho em bytes de um único vetor de entrada para cada formato UNPACK (vn<<2 | vl)
UNPACK_ELEM_BYTES = {
    0x0: 4,  0x1: 2,  0x2: 1,            # S-32, S-16, S-8
    0x4: 8,  0x5: 4,  0x6: 2,            # V2-32, V2-16, V2-8
    0x8: 12, 0x9: 6,  0xA: 3,            # V3-32, V3-16, V3-8
    0xC: 16, 0xD: 8,  0xE: 4,  0xF: 2,   # V4-32, V4-16, V4-8, V4-5
}


@dataclasses.dataclass
class VliwInst:
    pc: int
    raw64: int
    upper: int
    lower: int
    i_bit: bool
    e_bit: bool
    m_bit: bool
    d_bit: bool
    t_bit: bool
    is_branch: bool
    is_unconditional: bool
    branch_target: int | None
    is_indirect_branch: bool


def decode_vliw(pc: int, raw64: int) -> VliwInst:
    upper = (raw64 >> 32) & 0xFFFFFFFF
    lower = raw64 & 0xFFFFFFFF
    i_bit = bool((upper >> 31) & 1)
    e_bit = bool((upper >> 30) & 1)
    m_bit = bool((upper >> 29) & 1)
    d_bit = bool((upper >> 28) & 1)
    t_bit = bool((upper >> 27) & 1)

    is_branch = False
    is_uncond = False
    is_indirect = False
    target: int | None = None

    if not i_bit:
        top7 = (lower >> 25) & 0x7F
        if top7 in (0x20, 0x21, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F):
            is_branch = True
            is_uncond = top7 in (0x20, 0x21)  # B / BAL
            imm11 = lower & 0x7FF
            if imm11 & 0x400:
                imm11 -= 0x800
            target = (pc + 1 + imm11) & 0x7FF
        elif top7 in (0x24, 0x25):  # JR / JALR
            is_branch = True
            is_uncond = top7 == 0x24
            is_indirect = True

    return VliwInst(
        pc=pc,
        raw64=raw64,
        upper=upper,
        lower=lower,
        i_bit=i_bit,
        e_bit=e_bit,
        m_bit=m_bit,
        d_bit=d_bit,
        t_bit=t_bit,
        is_branch=is_branch,
        is_unconditional=is_uncond,
        branch_target=target,
        is_indirect_branch=is_indirect,
    )


def _step_const_vi(vi_state: Tuple[int | None, ...], pc: int, raw64: int) -> Tuple[int | None, ...]:
    """Atualiza estado abstrato de constantes VI[0..15] para resolver JR/JALR."""
    upper = (raw64 >> 32) & 0xFFFFFFFF
    lower = raw64 & 0xFFFFFFFF
    if (upper >> 31) & 1:
        return vi_state  # I-bit (LOI)

    top7 = (lower >> 25) & 0x7F
    ft = (lower >> 16) & 0xF
    fs = (lower >> 11) & 0xF
    fd = (lower >> 6) & 0xF
    op6 = lower & 0x3F
    vals = list(vi_state)
    vals[0] = 0

    if top7 == 0x40:
        if op6 < 0x3C:
            if op6 == 0x30 and fd != 0:  # IADD
                vals[fd] = ((vals[fs] + vals[ft]) & 0xFFFF) if (vals[fs] is not None and vals[ft] is not None) else None
            elif op6 == 0x31 and fd != 0:  # ISUB
                vals[fd] = ((vals[fs] - vals[ft]) & 0xFFFF) if (vals[fs] is not None and vals[ft] is not None) else None
            elif op6 == 0x32 and ft != 0:  # IADDI (imm5 signed)
                imm5 = fd - 32 if (fd & 0x10) else fd
                vals[ft] = ((vals[fs] + imm5) & 0xFFFF) if vals[fs] is not None else None
            elif op6 == 0x34 and fd != 0:  # IAND
                vals[fd] = (vals[fs] & vals[ft]) if (vals[fs] is not None and vals[ft] is not None) else None
            elif op6 == 0x35 and fd != 0:  # IOR
                vals[fd] = (vals[fs] | vals[ft]) if (vals[fs] is not None and vals[ft] is not None) else None
        else:
            sp2 = ((lower >> 4) & 0x7C) | (lower & 0x3)
            if sp2 in (0x34, 0x36) and fs != 0:  # LQI / LQD
                d = 1 if sp2 == 0x34 else -1
                vals[fs] = ((vals[fs] + d) & 0xFFFF) if vals[fs] is not None else None
            elif sp2 in (0x35, 0x37) and ft != 0:  # SQI / SQD
                d = 1 if sp2 == 0x35 else -1
                vals[ft] = ((vals[ft] + d) & 0xFFFF) if vals[ft] is not None else None
            elif sp2 in (0x3C, 0x3E, 0x68, 0x69) and ft != 0:  # MTIR / ILWR / XTOP / XITOP
                vals[ft] = None
    elif top7 == 0x08 and ft != 0:  # IADDIU
        imm15 = (lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)
        vals[ft] = ((vals[fs] + imm15) & 0xFFFF) if vals[fs] is not None else None
    elif top7 == 0x09 and ft != 0:  # ISUBIU
        imm15 = (lower & 0x7FF) | (((lower >> 21) & 0xF) << 11)
        vals[ft] = ((vals[fs] - imm15) & 0xFFFF) if vals[fs] is not None else None
    elif top7 in (0x04, 0x14, 0x16, 0x17, 0x18, 0x1A, 0x1B, 0x1C) and ft != 0:  # ILW / FS* / FM* / FCGET
        vals[ft] = None
    elif top7 in (0x10, 0x12, 0x13):  # FCEQ / FCAND / FCOR -> vi1
        vals[1] = None
    elif top7 in (0x21, 0x25) and ft != 0:  # BAL / JALR -> return PC = pc + 2
        vals[ft] = (pc + 2) & 0x7FF

    vals[0] = 0
    return tuple(vals)


def extract_reachable_cfg(micro_mem_u64: List[int], entry_pc: int) -> Tuple[Set[int], Set[int]]:
    """
    Percorre instruções alcançáveis respeitando obrigatoriamente 1 delay slot
    após branches e após o E-bit, propagando constantes VI para resolver saltos
    indiretos JR/JALR (como trampolins B->JR e sub-rotinas com múltiplos callsites).
    Retorna (PCs alcançáveis, líderes de BasicBlock).
    """
    entry = entry_pc & 0x7FF
    visited: Set[int] = set()
    leaders: Set[int] = {entry}
    init_vi: Tuple[int | None, ...] = tuple([0] + [None] * 15)

    # Limita estados (pc, vi_const) por PC para convergir em loops sem perder callsites distintos
    seen_states: Dict[int, List[Tuple[int | None, ...]]] = {}
    worklist: List[Tuple[int, Tuple[int | None, ...]]] = [(entry, init_vi)]

    def enqueue(target_pc: int, st: Tuple[int | None, ...]) -> None:
        t = target_pc & 0x7FF
        bucket = seen_states.setdefault(t, [])
        if st in bucket:
            return
        if len(bucket) >= 8:
            # Faz widening (join) das constantes para garantir convergência rápida
            merged = tuple(st[i] if st[i] == bucket[-1][i] else None for i in range(16))
            if merged in bucket:
                return
            bucket[-1] = merged
            worklist.append((t, merged))
            return
        bucket.append(st)
        worklist.append((t, st))

    enqueue(entry, init_vi)

    while worklist:
        pc, vi_st = worklist.pop()
        while True:
            visited.add(pc)
            raw = micro_mem_u64[pc]
            inst = decode_vliw(pc, raw)
            delay_pc = (pc + 1) & 0x7FF

            if inst.e_bit:
                visited.add(delay_pc)
                break

            if inst.is_branch:
                visited.add(delay_pc)
                top7 = (inst.lower >> 25) & 0x7F
                jr_src = (inst.lower >> 11) & 0xF
                jr_target_val = vi_st[jr_src] if inst.is_indirect_branch else None

                # Aplica escrita de BAL/JALR e depois o delay slot antes de saltar
                st_after_br = _step_const_vi(vi_st, pc, raw)
                st_after_delay = _step_const_vi(st_after_br, delay_pc, micro_mem_u64[delay_pc])
                fallthrough_pc = (pc + 2) & 0x7FF

                if inst.branch_target is not None:
                    leaders.add(inst.branch_target)
                    enqueue(inst.branch_target, st_after_delay)
                elif inst.is_indirect_branch and jr_target_val is not None:
                    t_pc = jr_target_val & 0x7FF
                    leaders.add(t_pc)
                    enqueue(t_pc, st_after_delay)

                # BAL (0x21), JALR (0x25) e branches condicionais alcançam PC+2
                if top7 != 0x20 and not (inst.is_indirect_branch and top7 == 0x24):
                    leaders.add(fallthrough_pc)
                    enqueue(fallthrough_pc, st_after_delay)
                break

            vi_st = _step_const_vi(vi_st, pc, raw)
            next_pc = delay_pc
            # Deduplicação por estado no fluxo linear (evita percorrer blocos já analisados com mesmo estado)
            bucket = seen_states.setdefault(next_pc, [])
            if vi_st in bucket:
                break
            if len(bucket) < 8:
                bucket.append(vi_st)
            else:
                merged = tuple(vi_st[i] if vi_st[i] == bucket[-1][i] else None for i in range(16))
                if merged in bucket:
                    break
                bucket[-1] = merged
                vi_st = merged
            pc = next_pc

    return visited, leaders


def _unpack_payload_bytes(cmd: int, num_qw: int, cl: int, wl: int) -> int:
    vn = (cmd >> 2) & 0x3
    vl = cmd & 0x3
    elem_bytes = UNPACK_ELEM_BYTES.get((vn << 2) | vl, 0)
    if elem_bytes == 0:
        return 0
    cl_eff = cl if cl > 0 else 1
    wl_eff = wl if wl > 0 else 1
    if cl_eff >= wl_eff:
        input_vecs = num_qw
    else:
        full_blocks = num_qw // wl_eff
        rem = num_qw % wl_eff
        input_vecs = full_blocks * cl_eff + min(rem, cl_eff)
    raw_bytes = input_vecs * elem_bytes
    return (raw_bytes + 3) & ~3


def scan_vif1_stream(stream: bytes) -> Dict[str, dict]:
    """
    Simula comandos VIF1 (STCYCL, MPG, MSCAL/MSCALF/MSCNT, UNPACK, DIRECT, STMASK/STROW/STCOL)
    para descobrir todos os kernels VU1 alcançáveis em um dump de stream VIF1.
    """
    micro_mem = [0] * 2048
    discovered: Dict[str, dict] = {}
    pos = 0
    n = len(stream)
    last_entry_pc = 0
    cl = 1
    wl = 1

    while pos + 4 <= n:
        (vifcode,) = struct.unpack_from("<I", stream, pos)
        pos += 4
        cmd = (vifcode >> 24) & 0x7F
        num = (vifcode >> 16) & 0xFF
        imm = vifcode & 0xFFFF

        if cmd == 0x01:  # STCYCL
            cl = imm & 0xFF
            wl = (imm >> 8) & 0xFF
        elif cmd == 0x20:  # STMASK
            pos += 4
        elif cmd in (0x30, 0x31):  # STROW / STCOL
            pos += 16
        elif cmd == 0x4A:  # MPG
            count = 256 if num == 0 else num
            dst_pc = imm & 0x7FF
            byte_len = count * 8
            if pos + byte_len > n:
                break
            for i in range(count):
                (w64,) = struct.unpack_from("<Q", stream, pos + i * 8)
                micro_mem[(dst_pc + i) & 0x7FF] = w64
            pos += byte_len
        elif cmd in (0x50, 0x51):  # DIRECT / DIRECTHL
            qwc = 65536 if imm == 0 else imm
            pos += qwc * 16
        elif cmd in (0x14, 0x15, 0x17):  # MSCAL / MSCALF / MSCNT
            entry_pc = last_entry_pc if cmd == 0x17 else (imm & 0x7FF)
            last_entry_pc = entry_pc
            reachable, leaders = extract_reachable_cfg(micro_mem, entry_pc)
            ordered_pcs = sorted(reachable)
            h = hashlib.blake2b(digest_size=8)
            h.update(struct.pack("<H", entry_pc))
            for rpc in ordered_pcs:
                h.update(struct.pack("<HQ", rpc, micro_mem[rpc]))
            prog_key = h.hexdigest()
            if prog_key not in discovered:
                discovered[prog_key] = {
                    "hash": f"0x{prog_key}",
                    "entry_pc": entry_pc,
                    "instruction_count": len(ordered_pcs),
                    "leaders": sorted(leaders),
                    "instructions": [[rpc, f"0x{micro_mem[rpc]:016x}"] for rpc in ordered_pcs],
                }
        elif (cmd & 0x60) == 0x60:  # UNPACK
            num_qw = 256 if num == 0 else num
            pos += _unpack_payload_bytes(cmd, num_qw, cl, wl)

    return discovered


def main(argv: List[str]) -> int:
    if len(argv) < 3:
        sys.stderr.write("Usage: mpg_extractor.py <vif1_dump.bin> <vu1_manifest.json>\n")
        return 1
    data = pathlib.Path(argv[1]).read_bytes()
    progs = scan_vif1_stream(data)
    pathlib.Path(argv[2]).write_text(json.dumps(progs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
