#include <cuda_runtime.h>
#include "xolotl/kernels/iq_kernels.hpp"
#include "xolotl/kernels/exl3_kernels.hpp"
#include "xolotl/core/peer_experts.hpp"
#include "xolotl/kernels/cpu/expert_layout.hpp"
#include <sstream>
#include <fstream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <numeric>
using namespace xolotl::kernels;
#define CK(x) do {cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
constexpr int n=5120,f=2304;
template<typename T>T* alloc(size_t len){T*p;CK(cudaMalloc(&p,len*sizeof(T)));return p;}
template<typename T>T* upload(std::vector<T> v){auto p=alloc<T>(v.size());CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
std::vector<float> run(int dev,int gt,int dt,const std::vector<char>& blob,int rows){
 CK(cudaSetDevice(dev));
 auto w=upload(blob);
 auto ptr=upload<unsigned long long>({(unsigned long long)w,(unsigned long long)w});
 auto starts=upload<int>({0,rows,2*rows}),count=upload<int>({2,2*rows});
 std::vector<int> idx(2*rows);std::iota(idx.begin(),idx.end(),0);auto ids=upload(idx);
 std::vector<float> x(n*2*rows);for(int i=0;i<int(x.size());++i)x[i]=0.1f*std::sin(i*0.793)+0.04f*std::cos(i*0.013);
 auto in=upload(x),out=alloc<float>(x.size()); CK(cudaMemset(out,255,x.size()*4));
 auto L=native_expert_layout(gt,dt,n,f);
 if(L.bytes!=blob.size())exit(3);
 auto scratch=alloc<char>(native_expert_scratch_bytes(L,2*rows));
 auto q=alloc<char>(2*rows*n*2);
 auto v=upload<unsigned>({unsigned(L.bytes-6*(n+f)),unsigned(L.bytes-6*(n+f))});
 auto d=upload<unsigned>({unsigned(L.down_off),unsigned(L.down_off)});
 Exl3RateBucket gu{gt,0,2,L.up_off},dn{dt,0,2,0};
 if(gt>=160)exl3_expert_grouped_v8(n,f,ptr,starts,count,ids,ids,v,d,ids,&gu,1,ids,&dn,1,2*rows,in,scratch,out,nullptr);
 else{
 quantize_q8_1_rows(in,2*rows,n,q,nullptr);
 native_grouped_set_dependents(false);
 native_expert_grouped(L,ptr,starts,count,ids,ids,2,2*rows,q,scratch,out,nullptr);
 }
 CK(cudaGetLastError());CK(cudaDeviceSynchronize());CK(cudaMemcpy(x.data(),out,x.size()*4,cudaMemcpyDeviceToHost));
 for(void* p:std::vector<void*>{w,ptr,starts,count,ids,in,out,scratch,q,v,d})CK(cudaFree(p));
 return x;
}
bool mixed(){
 using xolotl::core::PeerExperts;
 std::ifstream cases("cases");int id,g,d,size;
 std::vector<int> gt,dt,ids,kind;
 std::vector<int64_t> sizes;
 std::ostringstream lines;
 std::vector<float> refs;
 long long total=0;
 constexpr int r=4;
 while(cases>>id>>g>>d>>size){
  lines<<"e 0 "<<id-1<<" "<<g<<" "<<d<<" "<<g<<" "<<size<<"\n";
  gt.push_back(g);dt.push_back(d);sizes.push_back(size);total+=size;
  std::vector<char>b(size);if(!std::ifstream(std::to_string(id),std::ios::binary).read(b.data(),size))return false;
  auto y=run(0,g,d,b,r);refs.insert(refs.end(),y.begin(),y.begin()+n*r);
 }
 int k=gt.size();
 std::string err;
 auto ok=[&](bool success){if(!success){fprintf(stderr,"peer: %s\n",err.c_str());exit(6);}};
 std::string layout="# experts v8: (n_expert "+std::to_string(k)+", total "+std::to_string(total)+")\n0 163 163 0 18800640 163\n"+lines.str();
 ok(cpu::expert_layout_load_text(layout,1,k,err,n,f));
 CK(cudaSetDevice(0));
 float *x,*out;
 CK(cudaHostAlloc(&x,n*r*4,cudaHostAllocPortable|cudaHostAllocMapped));
 CK(cudaHostAlloc(&out,n*r*k*4,cudaHostAllocPortable|cudaHostAllocMapped));
 for(int i=0;i<n*r;i++)x[i]=0.1f*std::sin(i*0.793)+0.04f*std::cos(i*0.013);
 for(int i=0;i<r*k;i++){ids.push_back(i%k);kind.push_back(2);}
 PeerExperts::set_capacity(128);
 PeerExperts peer;
 ok(peer.open_plain(1,1,k,n,f,out,err));
 ok(peer.set_stq_layer(0,gt,dt,err));ok(peer.open_slots(sizes,err));
 for(int i=0;i<k;i++){
  std::vector<uint8_t> b(sizes[i]);if(!std::ifstream(std::to_string(i+1),std::ios::binary).read((char*)b.data(),sizes[i]))return false;
  peer.slot_in(i,b.data(),0,b.size());ok(peer.read_wait(err));peer.admit(0,i,i);
 }
 std::fill_n(out,n*r*k,NAN);
 ok(peer.launch(0,x,ids.data(),r,k,kind.data(),err,out));ok(peer.finish(out,err));
 double worst=0;
 for(int i=0;i<k;i++){
  double err1=0,base=0;
  for(int j=0;j<r*n;j++){float ref=refs[i*r*n+j];err1+=fabs(out[((j/n)*k+i)*n+j%n]-ref);base+=fabs(ref);}
  if(!(base>0 && err1/base<0.005)){fprintf(stderr,"mixed expert %d rel %.6g\n",i,err1/base);return false;}
  worst=std::max(worst,err1/base);
 }
 printf("PeerExperts mixed %d rows worst relative L1 %.6g\n",r*k,worst);
 peer.close();CK(cudaFreeHost(x));CK(cudaFreeHost(out));return true;
}
int main(){
 for(int dev:{0,1}){cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,dev));printf("%d %s\n",dev,p.name);if(p.major!=(dev?7:8))return 4;}
 std::ifstream cases("cases");int id,g,d,size,total=0,bad=0;
 while(cases>>id>>g>>d>>size){
 std::vector<char> b(size);if(!std::ifstream(std::to_string(id),std::ios::binary).read(b.data(),size))return 5;
 for(int r:{1,4,8}){
 printf("%d/%d rows %d ",g,d,r);fflush(stdout);
 auto a=run(0,g,d,b,r),v=run(1,g,d,b,r);
 double err=0,base=0;for(size_t i=0;i<a.size();i++){err+=fabs(a[i]-v[i]);base+=fabs(a[i]);}
 printf("relative L1 %.6g\n",err/base);bad+=!(base>0 && err/base<0.005);total++;
 }}
 printf("%d cases, %d failed\n",total,bad);return bad||total!=39||!mixed();
}
