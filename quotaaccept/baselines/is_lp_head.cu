// Head LP as a capacitated flow on <=5 tokens. Initial allocation gives each
// unordered pair to its later-ranked endpoint. cap[i][j] is mass currently
// assigned to i that can be reassigned to j. Moving surplus along a path
// increases sum min(p,r) by its bottleneck and preserves internal marginals.
// At termination no path connects surplus to deficit; the reachable cut is
// a certificate of optimality. Shortest augmenting paths (Edmonds-Karp).
extern "C" __global__ void solve_head(const double *p, const double *a,
                                     const double *b, double *w, int s) {
    double cap[5][5]={}, excess[5], ta=1., tb=1.;
    for(int i=0;i<s;++i){ta-=a[i]; tb-=b[i];}
    for(int i=0;i<s;++i){
        double m=a[i]*b[i]+a[i]*fmax(tb,0.)+b[i]*fmax(ta,0.);
        for(int j=0;j<i;++j){
            cap[i][j]=a[i]*b[j]+b[i]*a[j];
            m+=cap[i][j];
        }
        excess[i]=m-p[i];
    }
    for(;;){
        int prev[5], queue[5], n=0, end=-1;
        for(int i=0;i<s;++i){
            prev[i]=-1;
            if(excess[i]>0.){prev[i]=i; queue[n++]=i;}
        }
        for(int q=0;q<n && end<0;++q){
            int i=queue[q];
            for(int j=0;j<s;++j){
                if(prev[j]>=0 || cap[i][j]<=0.)continue;
                prev[j]=i;
                if(excess[j]<0.){end=j;break;}
                queue[n++]=j;
            }
        }
        if(end<0)break;
        double f=-excess[end]; int start=end;
        while(prev[start]!=start){
            f=fmin(f,cap[prev[start]][start]);
            start=prev[start];
        }
        f=fmin(f,excess[start]);
        excess[start]-=f; excess[end]+=f;
        for(int j=end;j!=start;j=prev[j]){
            int i=prev[j];
            cap[i][j]-=f; cap[j][i]+=f;
        }
    }
    for(int i=0;i<s;++i){
        w[i*s+i]=.5;
        for(int j=0;j<i;++j){
            double z=cap[i][j]+cap[j][i];
            double v=z>0.?cap[i][j]/z:.5;
            w[i*s+j]=v; w[j*s+i]=1.-v;
        }
    }
}
