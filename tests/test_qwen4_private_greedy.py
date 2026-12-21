"""Exercise the real private lease, allocator watermarks and compact QSA edits on the host."""

import os
from pathlib import Path
import subprocess


def test_greedy_private_state_and_compact_ranges(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    allocator = (src / "core/rpu_spm_allocator.cpp").read_text()
    # Keep the real bump/reset logic. Initialization is the only hardware operation.
    methods = [
        allocator[allocator.index("uint32_t SpmAllocator::alloc_temporary("):
                  allocator.index("SpmAllocator::AliasedPlan SpmAllocator::")],
        allocator[allocator.index("uint32_t SpmAllocator::alloc_persistent("):
                  allocator.index("void SpmAllocator::register_instance(")],
    ]
    stack = (src / "ops/qwen4_tp_layer_stack.inc").read_text()
    begin = stack.index("            const int previous = b.complete27;")
    end = stack.index("            } else for (int r=0; r<rows;", begin)
    patch = stack[begin:end]
    test = tmp_path / "private_state.cpp"
    test.write_text(r"""
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
namespace at {
struct Tensor {
    const void *identity=nullptr, *data=nullptr;
    const void* unsafeGetTensorImpl() const { return identity ? identity : this; }
    const void* data_ptr() const { return data ? data : this; }
};
}
#include "ops/qwen4_a2_private.h"
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("guard"); } while (0)
void SpmAllocator::init() { initialized_ = true; }
SpmAllocator::~SpmAllocator() = default;
""" + "".join(methods) + r"""
namespace c10 { using Half = float; }
struct Slot { int complete27; };
constexpr int tp = 8;
float* flush_start;
int flush_bytes;
void rpu_ddr_flush_force_sized(float* p, int n) { flush_start=p; flush_bytes=n; }
void mask(int stripe, int64_t pos, Slot& b, float* bias) {
    int next_complete27 = -1;
    int64_t stats27_[7]{};
    bool patch27=true;
""" + patch + r"""
    }
    assert(next_complete27==(pos+1)/4 && stats27_[4]==1 && stats27_[5]==flush_bytes);
    b.complete27=next_complete27;
}
using namespace qwen4_a2;
using Scope = SpmAllocator::ScopedPersistent;

void watermarks() {
    static_assert(!std::is_copy_constructible_v<Scope> && !std::is_move_constructible_v<Scope>);
    auto& a=SPM_ALLOC;
    assert(!a.is_initialized());
    struct Bank { at::Tensor keys, values, raw, pool; };
    std::array<Bank, 10> banks;
    std::array<at::Tensor, 30> state;
    int decoder;
    {
        Lease lease(true, banks, state);
        lease.acquire27(&decoder);
        assert(!lease.held27);
    }
    a.init();
    assert(!current);
    static_assert(Lease::gamma_bytes == 4096 && Lease::mixer_offset == 8192);
    static_assert(Lease::index_offset == 9216 && Lease::norm_stride == 9728);
    static_assert(Lease::norm_bytes == 379392);
    static_assert(Lease::packed_bytes == 357120);
    for (int64_t start : {131071, 131072, 131073, 133112, 133119, 133120}) {
        for (int steps=0; steps<=12; ++steps) {
            auto end = start + steps - 1;
            bool short_read = start >= 131072 && end < 133120 && steps > 0 && steps <= 8;
            assert(short_index_request(start,end)==short_read);
            if (!short_read || steps<3) continue;
            Lease owner(true,banks,state);
            owner.begin27=start+1;
            owner.last27=end;
            owner.acquire27(&decoder,9,true,true);
            assert(!owner.reserved_rows() && !owner.keep_count && owner.norms);
            assert(owner.active27(&decoder,start+1,0));
            owner.held27.reset();
            owner.acquire27(&decoder,9,true);
            assert(owner.keep_count==1 && owner.keep_width==4352 && owner.norms);
        }
    }
    for (int begin : {105,2049,4097,8190,8193,16385,32769,40961,53249,65535,65537,
                      94209,131073,139265,143361,155649,196609,262129}) {
        Lease hold(true,banks,state);
        hold.begin27=begin;
        hold.last27=begin+(begin>262000?14:126);
        const bool fits=begin!=8190 && begin!=143361 && begin!=155649;
        uint32_t previous=0;
        for (bool want : {false,true,false,true}) {
            hold.acquire27(&decoder,9,want);
            assert(hold.active27(&decoder,begin,0) && hold.norm_sources.empty());
            assert(hold.norms==(want && fits));
            const bool packed=want && (begin==32769 || begin==53249 || begin==139265);
            assert(hold.packed_norms==packed);
            assert(hold.norm_space()==(packed ? 357120 : want && fits ? Lease::norm_bytes : 0));
            if (begin==32769) assert(hold.keep_count==(packed ? 6 : 7));
            if (begin==16385) assert(hold.keep_count==(want ? 7 : 9));
            assert(hold.tile_offset()==hold.held27->offset()+hold.norm_space());
            if (!want) previous=hold.reserved_rows();
            assert(hold.reserved_rows()<=previous);
            if (previous) {
                assert(hold.keep_count>=1);
                int stripe=512;
                while (32*stripe<=begin) stripe*=2;
                assert(hold.reserved_rows()>=stripe && hold.keep_width*32>hold.last27);
            }
            assert(hold.tile_offset()+hold.reserved_rows()*row_bytes==SpmAllocator::SPM_USABLE-Lease::bytes27);
            assert(a.total_used()+1440*1024<=SpmAllocator::SPM_PLANNING_BUDGET);
            assert(!hold.active27(&a,begin,0) && !hold.active27(&decoder,begin+1,0));
            if (begin>=8193 && !previous) {
                assert(!hold.reserved_rows());
                assert(a.total_used()+8192*row_bytes+1440*1024<=SpmAllocator::SPM_PLANNING_BUDGET);
            }
            if (hold.norms) {
                for (int j=0;j<39;++j) {
                    const auto row=hold.held27->offset()+hold.norm_offset(j);
                    const int width = !packed || (1+j)%4==3 ? Lease::norm_stride : Lease::mixer_offset+768;
                    assert(hold.norm_offset(j)+width==hold.norm_offset(j+1));
                    assert(row % SpmAllocator::ALIGN==0);
                    assert(row+width<=hold.tile_offset());
                    if (j==38) assert(row+width==hold.tile_offset());
                }
                hold.norm_sources.assign(128,100);
            }
            hold.held27.reset();
            assert(a.total_used()==0 && !hold.active27(&decoder,begin,0));
        }
    }
    {
        struct Page {
            struct { int rank=3; int dim() const { return rank; } } keys;
            int64_t cap=262144;
            int64_t capacity() const { return cap; }
        };
        std::array<Page,10> pages{};
        at::Tensor down, up;
        for (int64_t start : {32767,32768,32769,33789,33790,33791,33792,36864,40957,40958,40959,40960,
                              65535,65536,65537,66557,66558,66559,66560,69629,69630,69631,69632,
                              131071,131072,131080,133117,133118,133119,133120,135168,
                              139261,139262,139263,139264,262143,262144}) {
            for (int steps : {0,1,2,3,8,9,128,1024,1025,2048,2049,4096,4097,8192,8193}) {
                for (bool publish : {false,true}) {
                    const auto last=start+steps-1;
                    Lease owner(true,banks,state);
                    const bool allowed=steps>=3 &&
                        ((start>=32768 && last<40960) ||
                         (start>=65536 && last<69632) ||
                         (start>=131072 && last<139264));
                    assert(!owner.initial_load(start));
                    assert(owner.plan_initial(pages,start,last,publish,down,up)==allowed);
                    if (!allowed) {
                        assert(!owner.initial_down && !owner.initial_up && owner.begin27<0);
                        continue;
                    }
                    assert(owner.initial_load(start) && !owner.initial_load(start+1));
                    assert(owner.export27==publish && owner.last27==last);
                    assert(!owner.plan_initial(pages,start,last,publish,up,down));
                    assert(owner.initial_down==&down && owner.initial_up==&up);
                    { Lease nested(true,banks,state); assert(!owner.initial_load(start));
                      assert(!nested.plan_initial(pages,start,last,publish,down,up)); }
                    assert(owner.initial_load(start));
                    // A cold or unavailable mixer leaves append two eligible.
                    assert(owner.plan27(pages,start+1,last,publish)==last+2);
                    assert(!owner.initial_down && !owner.initial_up && !owner.initial_load(start+1));
                    assert(owner.begin27==start+1 && owner.last27==last && owner.export27==publish);
                }
            }
        }
        for (int start : {32768,65536,131072}) {
            const int width=start==32768 ? 1280 : start==65536 ? 2176 : 4352;
            const int keep=start==32768 ? 6 : start==65536 ? 3 : 1;
            const int end=start+(start==65536 ? 4096 : 8192)-1;
            assert(width27(start/16,end+1)!=width);
            for (int pos=start;pos<=end;++pos)
                assert(width27(start/16,pos)==width);
            for (auto& page:pages) {
                Lease owner(true,banks,state);
                page.cap=end;
                assert(!owner.plan_initial(pages,start,end,false,down,up));
                page.cap=end+1; page.keys.rank=7;
                assert(!owner.plan_initial(pages,start,end,true,down,up));
                page.keys.rank=3;
                assert(owner.plan_initial(pages,start,end,true,down,up));
                assert(!owner.held27);
                {
                    Scope clash(4096);
                    owner.acquire27(&decoder,9,true);
                    assert(!owner.held27);
                }
                owner.acquire27(&decoder,9,true);
                assert(owner.active27(&decoder,start,0) && owner.initial_load(start));
                assert(!owner.active27(&state,start,0) && !owner.active27(&decoder,start,1));
                assert(owner.norms && owner.keep_count==keep && owner.keep_width==width);
                assert(owner.packed_norms==(start==32768));
                assert(owner.held27->current() && a.total_used()+1440*1024<=SpmAllocator::SPM_PLANNING_BUDGET);
                assert(short_index_request(start,start+7)==(start==131072));
                page.cap=262144;
            }
            assert(!current && !a.total_used());
            for (bool publish : {false, true}) {
                Lease owner(true,banks,state);
                assert(owner.plan_initial(pages,start,end,publish,down,up));
                assert(!owner.start_spm_only(&decoder,start));
                owner.acquire27(&decoder,9,true);
                assert(!owner.start_spm_only(&decoder,start));
                owner.join27=true;
                assert(!owner.start_spm_only(&state,start));
                assert(!owner.start_spm_only(&decoder,start+1));
                assert(owner.start_spm_only(&decoder,start)==!publish);
                assert(!owner.start_spm_only(&decoder,start));
                assert(!owner.can_read_prefix(&decoder,start,1,39));
                assert(!owner.ready_for_append(start));
                owner.cursor27=start+1;
                assert(owner.ready_for_append(start+1)==!publish);
                assert(!owner.ready_for_append(start+2));
                { Lease nested(true,banks,state);
                  assert(!owner.ready_for_append(start+1)); }
                owner.join27=false;
                assert(!owner.ready_for_append(start+1));
                owner.join27=true;
                owner.layer27=1;
                assert(!owner.ready_for_append(start+1));
                for (int pos : {start,start+1,end}) {
                    owner.cursor27=pos;
                    assert(owner.can_read_prefix(&decoder,pos,1,39)==!publish);
                    assert(!owner.can_read_prefix(&decoder,pos,1,19));
                    assert(!owner.can_read_prefix(&decoder,pos,20,20));
                    assert(!owner.can_read_prefix(&state,pos,1,39));
                    assert(!owner.can_read_prefix(&decoder,pos+1,1,39));
                    { Lease nested(true,banks,state);
                      assert(!owner.can_read_prefix(&decoder,pos,1,39)); }
                }
                owner.cursor27=end+1;
                assert(!owner.can_read_prefix(&decoder,end+1,1,39));
                owner.cursor27=end;
                owner.export27=true;
                assert(!owner.can_read_prefix(&decoder,end,1,39));
                owner.export27=false;
                owner.held27.reset();
                assert(!owner.can_read_prefix(&decoder,end,1,39));
                owner.layer27=0;
                assert(!owner.ready_for_append(end));
            }
        }
        {
            Lease owner(true,banks,state);
            assert(!owner.plan_initial(pages,32768,65540,false,down,up));
            assert(!owner.plan_initial(pages,65536,131076,false,down,up));
            assert(!owner.plan_initial(pages,40957,40960,false,down,up));
            assert(!owner.plan_initial(pages,69629,69632,false,down,up));
            assert(!owner.plan_initial(pages,139261,139264,false,down,up));
        }
        for (int start : {32768,65536,131072}) {
            // Equal positions can have different capacities after growth.
            // A single short bank keeps the first append on the original path.
            const int next=start+1024;
            for (auto& page : pages) {
                Lease owner(true,banks,state);
                page.cap=next;
                assert(!owner.plan_initial(pages,next-2,next,false,down,up));
                assert(!owner.initial_down && !owner.initial_up && owner.begin27<0);
                assert(owner.plan27(pages,next-1,next,false)==next+1);
                assert(owner.begin27<0);
                page.cap=262144;
                assert(owner.plan_initial(pages,next-2,next,false,down,up));
            }
        }
        for (int64_t invalid : {int64_t(-1),INT64_MIN,INT64_MAX}) {
            Lease owner(true,banks,state);
            assert(!owner.plan_initial(pages,invalid,131079,false,down,up));
            assert(!owner.plan_initial(pages,32768,invalid,true,down,up));
        }
        assert(!current && a.total_used()==0);
        Lease off(false,banks,state);
        assert(!off.plan_initial(pages,131072,131079,true,down,up));
    }
    // Losing even one more 256-byte block of headroom can change the
    // tight plan. Recalculate the layout on each new acquisition.
    for (int bytes : {256,512,64*1024}) {
        a.alloc_temporary(bytes);
        Lease hold(true,banks,state);
        hold.begin27=32769;
        hold.last27=32895;
        hold.acquire27(&decoder,9,true);
        assert(hold.norms && hold.keep_count==(bytes<=256?6:5));
        assert(a.total_used()+1440*1024<=SpmAllocator::SPM_PLANNING_BUDGET);
        hold.held27.reset();
        a.reset_temporary();
    }
    for (int begin : {8193,16385,32769,65537,131073,196609,262129}) {
        Lease hold(true,banks,state);
        hold.begin27=begin;
        hold.last27=begin+(begin>262000?14:126);
        hold.acquire27(&decoder,9);
        assert(hold.active27(&decoder,begin,0));
        const int slots=begin<30000?9:begin==32769?7:begin==65537?3:begin==131073?1:0;
        assert(hold.keep_count==slots && hold.reserved_rows()<=Lease::max_rows);
        assert(hold.held27->offset()+hold.reserved_rows()*row_bytes==SpmAllocator::SPM_USABLE-Lease::bytes27);
        if (!slots) continue;
        const int width=hold.keep_width;
        const int end=4*8*width;
        assert(end>hold.last27);
        assert(a.total_used()+1440*1024<=SpmAllocator::SPM_PLANNING_BUDGET);
        assert(!hold.match_tiles(begin,width,true));
        hold.keep_next=begin+1;
        assert(hold.match_tiles(begin+1,width,true));
        assert(!hold.match_tiles(begin+1,width,true));
        hold.keep_next=begin+2;
        assert(!hold.match_tiles(begin+3,width,true));
        hold.keep_next=begin+3;
        assert(!hold.match_tiles(begin+3,width,false));
        assert(!hold.match_tiles(begin+3,width,true));
        hold.keep_next=begin+4;
        assert(!hold.match_tiles(begin+4,width+128,true));
        hold.keep_next=begin+5;
        auto& pool=banks[slots-1].pool;
        pool.data=&decoder;
        assert(!hold.match_tiles(begin+5,width,true));
        hold.keep_next=begin+6;
        assert(hold.match_tiles(begin+6,width,true));
        hold.keep_next=begin+7;
        pool.identity=&state;
        assert(!hold.match_tiles(begin+7,width,true));
        pool.data=pool.identity=nullptr;
    }
    assert(!current && a.total_used()==0);
    for(int begin=8193;begin<262144;++begin) {
        Lease hold(true,banks,state);
        hold.begin27=begin;
        const int last=std::min(begin+127,262143);
        hold.last27=last;
        hold.plan_tiles(9);
        if (!hold.keep_count) continue;
        int stripe=512;
        while (32*stripe<=begin) stripe*=2;
        assert(last<32*stripe && hold.reserved_rows()>=stripe && hold.reserved_rows()<=Lease::max_rows);
        for(int pos : {begin,begin+1,last}) {
            int w=width27(stripe,pos);
            assert(hold.keep_width==(w?w:stripe));
            assert(pos/4<8*hold.keep_width);
        }
    }
    try {
        Lease lease(true,banks,state);
        assert(current==&lease && lease.states[39]==&banks[9].pool && lease.states[69]==&state[29]);
        { Lease nested(true,banks,state); assert(!current); }
        assert(current==&lease);
        for (int start : {0, 1, 2, 104, 2048, 2051, 4096, 8189, 8190, 8191, 8192, 8193, 16383, 16384, 32767, 32768, 262140}) {
            lease.begin27=start+1;
            lease.last27=start+2;
            assert(!lease.eligible27(start) && !lease.eligible27(start+2));
            assert(lease.eligible27(start+1)==(start>=1 && (start+2<8192 || start>=8192)));
            lease.last27=start+1;
            assert(!lease.eligible27(start+1));
            lease.last27=262144;
            assert(!lease.eligible27(start+1));
        }
        struct Page {
            struct { int rank=7; int dim() const { return rank; } } keys;
            int64_t cap=256;
            int64_t capacity() const { return cap; }
        };
        std::array<Page,10> pages{};
        assert(lease.plan27(pages,105,870,false)==257);
        assert(lease.begin27==105 && lease.last27==255 && lease.export27);
        pages.back().cap=107;
        assert(lease.plan27(pages,105,200,false)==108 && lease.last27==106 && lease.export27);
        pages.back().cap=106;
        assert(lease.plan27(pages,105,200,false)==107 && lease.begin27<0 && !lease.export27);
        pages.back().cap=105;
        assert(lease.plan27(pages,105,200,true)==106 && lease.begin27<0);
        for (auto& page : pages) page.cap=512;
        assert(lease.plan27(pages,257,500,false)==502 && lease.last27==500 && !lease.export27);
        assert(lease.plan27(pages,257,500,true)==502 && lease.export27);
        for (auto& page : pages) page.cap=8192;
        assert(lease.plan27(pages,8190,8200,false)==8193);
        assert(lease.begin27==8190 && lease.last27==8191 && lease.export27);
        assert(lease.plan27(pages,8192,8200,false)==8193 && lease.begin27<0);
        for (auto& page : pages) { page.keys.rank=3; page.cap=262144; }
        pages[4].keys.rank=7;
        assert(lease.plan27(pages,8193,8200,false)==8194 && lease.begin27<0);
        pages[4].keys.rank=3;
        assert(lease.plan27(pages,8193,8200,false)==8202 && lease.last27==8200 && !lease.export27);
        assert(lease.plan27(pages,262140,262143,true)==262145 && lease.last27==262143 && lease.export27);
        lease.begin27=32769;
        lease.last27=32770;
        assert(lease.eligible27(32769) && !lease.eligible27(32768) && !lease.eligible27(32770));
        lease.acquire27(&decoder);
        assert(lease.held27 && lease.active27(&decoder,32769,0));
        assert(!lease.active27(&decoder,32770,0) && !lease.active27(&decoder,32769,1));
        assert(!lease.active27(&state,32769,0));
        const auto top=lease.held27->offset();
        static_assert(Lease::bytes27==4177920 && Lease::stride27==139264);
        assert(top==SpmAllocator::SPM_USABLE-Lease::bytes27 && top%256==0);
        for(int l=0;l<40;++l) if(l%4!=3) {
            auto begin=top+(l-l/4)*Lease::stride27;
            assert(begin>=top && begin+Lease::stride27<=SpmAllocator::SPM_USABLE);
        }
        assert(a.alloc_temporary(top)==0);
        try { a.alloc_temporary(1); assert(false); } catch (const std::runtime_error&) {}
        a.reset_temporary();
        assert(lease.active27(&decoder,32769,0));
        { Scope child(1); assert(!lease.held27->current() && child.current()); }
        assert(lease.held27->current());
        throw 4;
    } catch(int e) { assert(e==4); }
    assert(!current && a.total_used()==0);
    {
        Scope stale(256);
        auto off=stale.offset();
        a.reset_all();
        auto next=a.alloc_persistent(256);
        assert(off==next && !stale.current());
    }
    assert(a.persistent_used()==256);
    {
        Lease lease(true,banks,state);
        lease.acquire27(&decoder);
        assert(!lease.held27);
        a.reset_all();
        a.alloc_temporary(1024*1024);
        lease.acquire27(&decoder);
        assert(!lease.held27);
        a.reset_all();
        a.alloc_super_persistent(256);
        lease.acquire27(&decoder);
        assert(!lease.held27);
    }
    assert(!current && a.super_persistent_used()==256);
}

void masks_and_scores() {
    for(int stripe: {2048,4096,8192}) {
        const int n=16*stripe, limit=32*stripe;
        const int want=n==32768 ? 1280 : n==65536 ? 2176 : 4352;
        assert(width27(stripe,n)==want && width27(stripe,n+127)==want);
        assert(!width27(stripe,n-1) && !width27(stripe,limit));
        int last=0;
        for(int pos=n;pos<limit;++pos) {
            const auto width=width27(stripe,pos);
            if (!width) {
                assert(8*stripe-(pos+1)/4<=2048);
                continue;
            }
            assert(width>=last && width<stripe && width%128==0 && width%192);
            assert(8*width>=(pos+1)/4 && 8*width-(pos+1)/4<=2048);
            if(width==last) continue;
            last=width;
            std::vector<int> moved(8*stripe,-1);
            for(int core=0;core<8;++core) for(int j=0;j<width;) {
                int row=core*width+j, block=std::min(stripe-row%stripe,width-j);
                assert(row/stripe<8 && block>0 && block%128==0);
                for(int k=0;k<block;++k) {
                    auto& dst=moved.at(stripe*(row/stripe)+row%stripe+k);
                    assert(dst==-1);
                    dst=core*width+j+k;
                }
                j+=block;
            }
            for(int i=0;i<8*stripe;++i) assert(moved[i]==(i<8*width ? i:-1));
        }
        const int end=8*stripe;
        std::vector<float> bias(end+2,17.f);
        Slot slot{n/4};
        std::fill_n(bias.data()+1,n/4,0.f);
        std::fill(bias.begin()+1+n/4,bias.end()-1,-65504.f);
        for(auto pos: {n, n+1, n+3, n+4, n+128, limit-1, n+2, n+3, n+7, n+7, n}) {
            flush_bytes=0;
            int old=slot.complete27, hi=(pos+1)/4;
            mask(stripe,pos,slot,bias.data()+1);
            assert(slot.complete27==hi && bias.front()==17.f && bias.back()==17.f);
            for(int j=0;j<end;++j) assert(bias[j+1]==(j<hi ? 0.f:-65504.f));
            if(hi==old) assert(!flush_bytes);
            else {
                int start=std::min(hi,old)/32*32;
                int final=(std::max(hi,old)+31)/32*32;
                assert(start>=0 && final<=end && flush_start==bias.data()+1+start);
                assert(flush_bytes==2*(final-start) && flush_bytes%64==0);
            }
        }
    }
    assert(!width27(1024,32768) && !width27(8192,262144));
}

void proofs() {
    int a,b;
    std::vector<unsigned char> buf(8192,0);
    assert(zero_bytes(buf.data(),buf.size()));
    assert(!zero_bytes(nullptr,4096) && !zero_bytes(buf.data(),1) && !zero_bytes(buf.data(),0));
    for(int k: {0,4095,4096,8191}) {
        buf[k]=128; assert(!zero_bytes(buf.data(),buf.size())); buf[k]=0;
    }
    int scans=0;
    int64_t hits=0;
    auto scan=[&]{++scans; return zero_bytes(buf.data(),buf.size());};
    TailProof27 proof;
    assert(proof.visit(&a,32768,10240,16384,scan,hits));
    assert(proof.visit(&a,32769,10240,16384,scan,hits) && hits==1 && scans==1);
    buf.back()=1;
    assert(!proof.visit(&b,32770,10240,16384,scan,hits));
    assert(!proof.visit(&b,32771,10240,16384,scan,hits) && hits==2 && scans==2);
    buf.back()=0;
    assert(proof.visit(&b,32772,11264,16384,scan,hits));
    assert(proof.visit(&b,32773,11264,32768,scan,hits));
    assert(proof.visit(&b,32780,11264,32768,scan,hits) && scans==5);
    assert(!proof.visit(&b,32781,8192,32768,scan,hits) && scans==5);
    assert(!proof.visit(nullptr,32781,11264,32768,scan,hits));
}
int main() { watermarks(); masks_and_scores(); proofs(); }
""")
    exe = tmp_path / "private_state"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(src),
                    str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_prefetched_index_live_row(tmp_path):
    """Replay the actual DMA emitter, including both sides of each graph cut."""
    src = Path(__file__).resolve().parents[1] / "src"
    selection = (src / "ops/qwen4_decode_group_selection.inc").read_text()
    stack = (src / "ops/qwen4_tp_layer_stack.inc").read_text()
    start = selection.index("    struct IndexRead27 {")
    fragment = selection[start:selection.index("    };", start) + 6]
    assert stack.index("b.index_dst27 = IndexRead27::destination") < stack.index("next[0] = execute(sig, b,")
    assert "emit_mutable_dst(pooled, replacement" in selection
    test = tmp_path / "index_dma.cpp"
    test.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace at {
struct Tensor {
    const void *identity=nullptr, *data=nullptr;
    const void* unsafeGetTensorImpl() const { return identity ? identity : this; }
    const void* data_ptr() const { return data ? data : this; }
};
}
#include "ops/qwen4_a2_private.h"
#undef SPM_ALLOC
#define TORCH_CHECK(ok, ...) do { if (!(ok)) throw std::runtime_error("guard"); } while (0)
constexpr int tp=8, index_width=128;
namespace c10 { using Half=uint16_t; }
constexpr uint32_t base=0x01000000, bank=0x00580000, distance=0x01000000;
struct Model {
    uint32_t addr(int core, uint32_t off) const {
        assert(core>=0 && core<tp && off < SpmAllocator::SPM_USABLE);
        return base+distance*core+off;
    }
} SPM_ALLOC;
struct Span { const uint64_t* pool; int row, n, ch; uint32_t dest; };
namespace graph_dma {
std::vector<Span> spans;
int started=0, joined=0, tracks=0;
void emit_barrier(int to, int from) {
    if (to) { assert(!from && !joined && to==2*(started+1)); ++started; }
    else { assert(started==tracks && from==2*(joined+1)); ++joined; }
}
void emit_mutable_src(const uint64_t* pool,int64_t off,uint32_t dest,size_t n,int ch) {
    assert(ch>=0 && ch<tp && (ch ? ch==started && !joined : joined==7));
    assert(n>0 && n%256==0 && off>=0 && off%256==0);
    spans.push_back({pool,int(off/256),int(n/256),ch,dest});
}
}
""" + fragment + r"""
int main() {
    using namespace graph_dma;
    uint64_t live=0;
    for (bool weighted : {false,true}) for (int lanes : {4,7}) {
        tracks=lanes;
        for (bool narrow : {false,true}) {
            int previous=-1, widths=0;
            uint64_t destination=0;
            for(int pos=32768;pos<262144;++pos) {
                int B=pos < 65536 ? 2048 : pos < 131072 ? 4096 : 8192;
                int width=narrow?qwen4_a2::width27(B,pos):B;
                if (!width) continue;
                destination=IndexRead27::destination(bank+base,width,pos);
                const int row=pos/4;
                assert(destination==SPM_ALLOC.addr(row/width,bank+256*(row%width)));
                if (width==previous) continue;
                ++widths;
                previous=width;
                spans.clear();
                started=joined=0;
                IndexRead27 read{bank+base,&live,width,lanes,true,&destination};
                const uint32_t dst = narrow ? bank - 0x210000u : bank;
                if (narrow) read.next_bank=dst+base;
                read.weighted=weighted;
                if(weighted && (lanes!=7 || (width!=2176 && width!=4352 && width!=8192))){
                    bool rejected=false;
                    try { read.start(); } catch(const std::runtime_error&) { rejected=true; }
                    assert(rejected && spans.empty() && !started && !joined);
                    read.weighted=false;
                }
                read.start();
                read.join();
                assert(started==lanes && joined==lanes);
                int amount[8]{};
                std::vector<int> owner(tp*width,-1);
                for (auto& s : spans) {
                    assert(s.ch>0 && s.ch<=lanes);
                    assert(s.pool==&live && s.row+s.n<=tp*width);
                    assert(s.dest==SPM_ALLOC.addr(s.row/width,dst+(s.row%width)*256));
                    assert(s.n+s.row%width<=width);
                    amount[s.ch]+=s.n;
                    for (int i=s.row;i<s.row+s.n;++i) {
                        assert(owner[i]==-1);
                        owner[i]=s.ch;
                    }
                }
                for(int i=0;i<tp*width;i++) assert(owner[i]>0);
                if (read.weighted) {
                    assert(spans.size()==14);
                    int center=width==8192?10720:width==4352?5920:2960;
                    int side=width==8192?9136:width==4352?4816:2408;
                    for(int c=1;c<=lanes;++c)assert(amount[c]==(c==4?center:side));
                } else assert(*std::max_element(amount+1,amount+lanes+1)
                       - *std::min_element(amount+1,amount+lanes+1)<=1);
                live=0x200000000ULL;
                for (auto& s:spans) assert(*s.pool==live);
                live=0;
                destination=IndexRead27::destination(bank+base,width,32*width-1);
                assert(*read.replacement==SPM_ALLOC.addr(7,bank+256*(width-1)));
                for(int invalid: {-1,32*width}) {
                    bool rejected=false;
                    try { (void)IndexRead27::destination(bank+base,width,invalid); }
                    catch(const std::runtime_error&) { rejected=true; }
                    assert(rejected);
                }
            }
            assert(narrow ? widths>=12 : widths==3);
        }
    }
}
""")
    exe = tmp_path / "index_dma"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(src),
                    str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_private_joined_addresses_check_every_bank(tmp_path):
    """Exercise the decoder's actual admission checks, with disjoint host doubles."""
    src = Path(__file__).resolve().parents[1] / "src"
    p=(src/'ops/qwen4_a2_private.h').read_text()
    p = p[p.index('constexpr int first_pos'):p.index('struct Lease;')]
    s=(src/'ops/qwen4_decode_graph.cpp').read_text()
    s = s[s.index('    bool admit_a2_24('):s.index('\npublic:\n    bool try_bind_columns25()')]
    main = r'''
#include <algorithm>
#include <array>
#include <vector>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#define TORCH_CHECK(ok, ...) do { if(!(ok)) throw std::runtime_error("fail"); } while(0)
static int calls=0;
namespace at {
constexpr int kHalf=1;
struct Tensor {
    int id=1,alias=0,type=kHalf,offset=0,dev=1;
    int64_t length=4096,cols=128;
    uint64_t addr=0;
    bool contig=true,rawclean=true;
    bool defined()const{return id!=0;}
    int device()const{return dev;}
    int scalar_type()const{return type;}
    bool is_contiguous()const{return contig;}
    int storage_offset()const{return offset;}
    int dim()const{return 2;}
    int64_t size(int j)const{return j?cols:length;}
    size_t nbytes()const{return 2*length*cols;}
    const void* unsafeGetTensorImpl()const{return reinterpret_cast<const void*>(uintptr_t(id));}
    bool is_alias_of(const Tensor& x)const{return alias==x.alias;}
    Tensor narrow(int,int,int)const{return *this;}
    Tensor cpu()const{return *this;}
    const void* data_ptr()const{return nullptr;}
};
}
namespace qwen4_a2 {
__A2__
struct Lease {
    bool join27=true,short_request=false;
    std::array<const at::Tensor*,70> states{};
    std::array<Proof,10> proofs{};
    std::array<TailProof27,10> tails27{};
};
Lease* current=nullptr;
}
bool g_rpu_ddr_flush_force_enabled=true,async=false;
struct RpuKernelGraph{static bool has_active(){return false;}};
bool rpu_graph_async_end_pending(){return async;}
bool rpu_graph_async_end_unconfirmed(){return false;}
uint64_t devaddr(const at::Tensor&t){++calls;return t.addr;}
struct Checker {
    int tp=8, a2_mode24_=2;
    bool short_full_index_=false;
    bool joined27_=true,index27_=true,stream27_=true,full27_=false,direct26_=true;
    int64_t a2_groups24_=0,a2_accept24_=0,a2_dirty24_=0,a2_hit24_=0,a2_fresh24_=0,a2_scan24_=0;
    static bool full_attention(int layer){return layer%4==3;}
    bool direct_tail26(const at::Tensor&t,int=0,int=0){return t.rawclean;}
__ADMIT__
};
int main(){
 using namespace qwen4_a2;
 Checker x;
 for(int variant=0;variant<=16;++variant){
  Lease lease;
  current=&lease;
  std::array<at::Tensor,70> native;
  for(int i=0;i<70;++i){
    auto& t=native[i];t.id=t.alias=100+i;
    t.addr=(uint64_t(1)<<34)+(uint64_t(i)<<25);
    if(i<40&&i%4==3)t.length=65536;
    lease.states[i]=&t;
  }
  if(variant==1)native[40].addr=native[39].addr;
  if(variant==2)native[64].alias=native[39].alias;
  if(variant==3)native[13].addr=0;
  if(variant==4)native[6].addr=UINT64_MAX-24;
  if(variant==5)native[41].offset=1;
  if(variant==6)native[39].rawclean=false;
  if(variant==7)native[27].cols=64;
  if(variant==8)native[67].dev=4;
  if(variant==9)native[39].type=5;
  if(variant==10)native[69].contig=false;
  if(variant==11)native[69].id=0;
  if(variant==12)async=true;else async=false;
  std::vector<at::Tensor> state;
  std::array<int,40> index{};
  int att=0,gdn=41;
  for(int j=0;j<39;++j){
    index[j]=state.size();
    if(j%4==2){for(int m=0;m<4;++m)state.push_back(native[att++]);}
    else state.push_back(native[gdn++]);
  }
  assert(att==40&&gdn==70&&state.size()==69);
  if(variant==13)state.back().id=11111;
  if(variant==14)state.pop_back();
  if(variant==15)state.clear();
  if(variant==16)lease.join27=false;
  std::array<uint64_t,70> a;
  a.fill(11);
  auto check=[&](int pos,int width,bool full){
    return x.admit_a2_24(8192,pos,1,39,index,state,&a,width,full);
  };
  calls=0;
  bool ok=check(131072,4352,false);
  assert(ok==(variant==0));
  if(!ok){for(auto e:a)assert(e==11);continue;}
  assert(calls==70);
  for(int i=0;i<69;++i)assert(a[i]==state[i].addr);
  assert(a.back()==11);
  state[0].addr=native[41].addr+=4096;
  assert(check(131073,4352,false)&&a[0]==native[41].addr&&calls==140);
  assert(check(262142,8192,true)&&calls==210);
  assert(x.admit_a2_24(8192,262142,1,39,index,state,nullptr,8192,true)&&calls==280);
  for(int first:{1,20}){
    Checker m;
    int aa=4*(first/4), gg=40+first-first/4, count=(first==1?19:20);
    std::array<int,40> ids{};
    std::vector<at::Tensor> part;
    for(int j=0;j<count;++j){
        ids[j]=part.size();
        if((j+first)%4==3)for(int k=0;k<4;++k)part.push_back(native[aa++]);
        else part.push_back(native[gg++]);
    }
    auto full=[&](int64_t p) {
        return m.admit_a2_24(8192,p,first,count,ids,part,nullptr,8192,true);
    };
    lease.short_request=false;
    assert(!full(131072));
    m.short_full_index_=true;
    assert(!full(131072));
    lease.short_request=true;
    assert(!full(131071) && full(131072) && full(133119) && !full(133120));
    auto last=native[69];
    for(int i=0;i<5;++i){
        const int pool=4*(first/4+i)+3;
        native[pool].rawclean=false;
        assert(full(131072));
        native[69].alias=native[pool].alias;
        assert(!full(131072));
        native[69]=last;
        native[69].addr=native[pool].addr;
        assert(!full(131072));
        native[69]=last;
        native[pool].rawclean=true;
    }
    async=true;
    assert(!full(131072));
    async=false;
    m.stream27_=false;
    assert(!full(131072) && !m.a2_scan24_ && !m.a2_groups24_);
  }
 }
 std::cout<<"39 layers, 69 bases, 16 negative controls, changed address, full and partial widths OK\n";
}
'''.replace('__A2__',p).replace('__ADMIT__',s)
    source = tmp_path / "admission.cpp"
    exe = tmp_path / "admission"
    source.write_text(main)
    subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O2", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_initial_gdn_requires_exact_replayable_mixer(tmp_path):
    """Compile the same signatures and admission code with a controllable graph cache."""
    src = Path(__file__).resolve().parents[1] / "src"
    infra = (src / "graph/graph_infra.h").read_text()
    decode = (src / "ops/qwen4_decode_graph.cpp").read_text()
    records = []
    for marker in ("struct GraphSignature {", "struct GraphSignatureHash {"):
        start = infra.index(marker)
        records.append(infra[start:infra.index("\n};", start) + 3])
    start = decode.index("GraphSignature graph_key(")
    records.append(decode[start:decode.index("\n}", start) + 2])
    methods = decode[decode.index("    GraphSignature mixer_key("):decode.index("    at::Tensor mix_fused(")]
    test = tmp_path / "mixer.cpp"
    test.write_text(r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>
#define TORCH_CHECK(ok, ...) assert(ok)
""" + "\n".join(records) + r"""
constexpr int hidden=2048;
namespace at {
using IntArrayRef=std::vector<int64_t>;
constexpr int kHalf=5;
struct Tensor {
    IntArrayRef shape;
    int64_t address=0;
    bool present=true, dense=true;
    int id=1, dtype=kHalf;
    bool defined() const { return present; }
    bool is_contiguous() const { return dense; }
    int device() const { return id; }
    int scalar_type() const { return dtype; }
    const IntArrayRef& sizes() const { return shape; }
};
}
int64_t devaddr(const at::Tensor& t) { return t.address; }
namespace qwen4_a2 {
struct Lease {
    const at::Tensor *initial_down, *initial_up;
    bool held27=false;
    const Lease* outer=nullptr;
};
inline const Lease* current=nullptr;
}
struct Allocator {
    bool init=true; int used=0;
    bool is_initialized() const { return init; }
    int total_used() const { return used; }
} SPM_ALLOC;
bool pending=false, unconfirmed=false;
bool rpu_graph_async_end_pending(){return pending;}
bool rpu_graph_async_end_unconfirmed(){return unconfirmed;}
struct Plan {
    std::vector<int64_t> words{11,22};
    auto graph_key_words() const { return words; }
};
struct RpuKernelGraph {
    enum class State { NEW, BUILT };
    State current=State::BUILT;
    static inline bool capturing=false, census=false;
    static bool has_active() { return capturing; }
    static RpuKernelGraph& active() { static RpuKernelGraph g;return g; }
    bool kernel_register_census_active() const { return census; }
    State state() const { return current; }
    bool enabled=true;
    bool replayable() const { return enabled; }
};
struct Cache {
    unsigned limit=3;
    unsigned max_entries() const { return limit; }
    std::unordered_map<GraphSignature,RpuKernelGraph,GraphSignatureHash> graphs;
    const RpuKernelGraph* lookup(const GraphSignature& k) const {
        auto it=graphs.find(k);
        return it==graphs.end() ? nullptr : &it->second;
    }
};
struct Slot {
    bool hc=true;
    at::Tensor y;
    uint64_t last_use=4;
};
struct Decode {
    std::array<int64_t,6> stats27_{};
    bool fused_hc_=true;
    static inline bool g_rpu_ddr_flush_force_enabled=true;
    int prepares=0;
    bool leave_pending=false;
    void prepare_mixer(const at::Tensor& down, const at::Tensor& up) {
        auto k=mixer_key(1,down,up);
        assert(!slots_.count(k) && !cache_.lookup(k));
        ++prepares;
        slots_[k]={};
        cache_.graphs[k]={};
        if(leave_pending)pending=true;
    }
    std::array<Plan*,3> hc_plans_{};
    std::unordered_map<GraphSignature,Slot,GraphSignatureHash> slots_;
    Cache cache_;
    at::Tensor expert_ids_;
    uint64_t clock_=8;
""" + methods + r"""
};
int main() {
    at::Tensor down{{256,4*hidden}, 0x1200}, up{{4*hidden,256}, 0x9800};
    qwen4_a2::Lease owner{&down,&up};
    Plan p;
    Decode m;
    m.hc_plans_[1]=m.hc_plans_[2]=&p;
    auto k=graph_key(25,"qwen4.decode.hc_fused",{1,8192,256,8192,0x1200,0x9800});
    k.dyn_dims=p.words;
    assert(m.mixer_key(1,down,up)==k);
    auto wrong=m.mixer_key(2,down,up);
    m.slots_[wrong].last_use=8;
    m.cache_.graphs[wrong]={};
    auto reject=[&]() {
        auto size=m.slots_.size();
        assert(!m.retain_initial_mixer(owner));
        assert(m.clock_==8 && m.slots_.size()==size && m.slots_.at(wrong).last_use==8);
        if(m.slots_.count(k)) assert(m.slots_.at(k).last_use==4);
    };
    reject();
    qwen4_a2::current=&owner;
    auto block=[&](auto& field, auto value) {
        auto old=field;
        field=value;
        reject();
        assert(m.prepares==0);
        field=old;
    };
    block(SPM_ALLOC.init,false);
    block(SPM_ALLOC.used,256);
    block(owner.held27,true);
    block(owner.outer,&owner);
    block(RpuKernelGraph::capturing,true);
    block(RpuKernelGraph::census,true);
    block(pending,true);
    block(unconfirmed,true);
    block(m.g_rpu_ddr_flush_force_enabled,false);
    block(m.cache_.limit,2);
    m.cache_.graphs[k]={};
    reject();
    assert(m.prepares==0);
    m.cache_.graphs.erase(k);
    m.slots_[k]={};
    reject();
    assert(m.prepares==0);
    // A different address computes another valid key. Inhibit new captures
    // here to test whether that different key could hit the current graph.
    qwen4_a2::current=nullptr;
    auto& g=m.cache_.graphs[k];
    auto& s=m.slots_.at(k);
    auto try_bad=[&](auto& field, auto value) {
        auto old=field;
        field=value;
        reject();
        field=old;
    };
    try_bad(owner.initial_down,nullptr);
    try_bad(owner.initial_up,nullptr);
    try_bad(m.fused_hc_,false);
    try_bad(m.g_rpu_ddr_flush_force_enabled,false);
    try_bad(m.hc_plans_[1],nullptr);
    try_bad(RpuKernelGraph::capturing,true);
    try_bad(m.cache_.limit,2);
    try_bad(s.hc,false);
    try_bad(s.y.present,false);
    try_bad(g.current,RpuKernelGraph::State::NEW);
    try_bad(g.enabled,false);
    try_bad(p.words[1],23);
    for (auto* t : {&up,&down}) {
        try_bad(t->address,t->address+256);
        try_bad(t->present,false);
        try_bad(t->dense,false);
        try_bad(t->id,2);
        try_bad(t->dtype,0);
        for (auto& dim : t->shape) try_bad(dim,dim-1);
    }
    assert(m.retain_initial_mixer(owner));
    assert(m.clock_==9 && s.last_use==9 && m.slots_.at(wrong).last_use==8);
    assert(m.slots_.size()==2 && m.cache_.graphs.size()==2);
    m.stats27_[1]=1;
    m.cache_.graphs.erase(k);
    assert(!m.retain_initial_mixer(owner) && m.clock_==9 && s.last_use==9);
    qwen4_a2::current=&owner;
    assert(!m.retain_initial_mixer(owner) && m.prepares==0); // missing graph only
    m.slots_.erase(k);
    assert(m.retain_initial_mixer(owner) && m.prepares==1 && m.clock_==10);
    assert(m.retain_initial_mixer(owner) && m.prepares==1 && m.clock_==11);
    m.slots_.erase(k);
    m.cache_.graphs.erase(k);
    m.leave_pending=true;
    assert(!m.retain_initial_mixer(owner) && m.prepares==2 && m.clock_==11);
}
""")
    exe = tmp_path / "mixer"
    subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O2", str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_resident_gdn_never_targets_original_banks(tmp_path):
    """Exercise the actual bank allocation, mutable address edits and store gate."""
    ops = Path(__file__).resolve().parents[1] / "src" / "ops"
    stack = (ops / "qwen4_tp_layer_stack.inc").read_text()
    decode = (ops / "qwen4_decode_graph.cpp").read_text()

    def block(text, start, end):
        assert text.count(start) == 1
        pos = text.index(start)
        return text[pos:text.index(end, pos)]

    allocate = block(stack, "                    if (spm_only) continue;", "\n                }")
    bind = block(stack, "                if (spm_only) {\n                    // The resident", "\n            }")
    scatter = block(decode, "            if (!keep_bank)\n", "\n\n")
    test = tmp_path / "resident_banks.cpp"
    test.write_text(r"""
#include <array>
#include <cstddef>
#include <cassert>
#include <cstdint>
#include <vector>
struct Tensor {
    uint64_t address;
    uint64_t data_ptr() const { return address; }
};
static int creates, publishes, writes;
namespace at {
Tensor empty_like(Tensor t) { ++creates; return {t.address + 1024}; }
}
static uint64_t devaddr(Tensor t) { return t.address; }
static void rpu_ddr_flush(uint64_t addr) { assert(addr >= 1024); ++publishes; }
static uint64_t expected;
static void rpu_launch_spm_scatter_ddr_dma_mutable(int, uint64_t *dst, int, int, int, int) {
    assert(expected && *dst == expected);
    ++writes;
}
static void check(bool spm_only, bool update_gdn, bool keep_bank) {
    constexpr int tp = 8, bank_size = 69632, rows = 1, r = 0;
    constexpr bool verify = false;
    creates = publishes = writes = 0;
    std::vector<Tensor> next;
    for (int i=1; i<=29; ++i) {
        const Tensor t{uint64_t(i)};
""" + allocate + r"""
    }
    const int count = spm_only ? 0 : 29;
    assert(next.size() == size_t(count));
    assert(creates == (update_gdn ? 0 : count) && publishes == creates);
    int bank = 0;
    for (uint64_t i=1; i<=29; ++i) {
        std::array<uint64_t, 14> live{};
        live[0] = i;
        live[2] = 0xbad;
""" + bind + r"""
        expected = spm_only ? 0 : (update_gdn ? i : i + 1024);
        assert(live[0] == i && live[2] == expected);
""" + scatter + r"""
    }
    assert(bank == count && writes == (keep_bank ? 0 : 29));
}
int main() {
    check(true, false, true);   // Private load
    check(true, true, true);    // Private carry
    check(false, false, true);  // Exportable load
    check(false, true, true);   // Exportable carry
    check(false, true, false);  // Final writeback into private banks
    check(false, false, false); // Initial non-resident snapshots
}
""")
    exe = tmp_path / "resident_banks"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                    str(test), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
