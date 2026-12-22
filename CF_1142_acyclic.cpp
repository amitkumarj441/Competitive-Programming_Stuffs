// Acyclic to Acyclic (https://codeforces.com/contest/2303/problem/G)

#include <charconv>
#include <cstdio>
#include <utility>

static const int N = 200005;
static int a[N], b[N], nxt[N];                 
static int head[N], aux[N], P[N], Q[N];      
static bool flipped[N];

static char ibuf[1 << 16], obuf[1 << 16];
static size_t ipos = 0, ilen = 0, opos = 0;

static inline int readChar() {
    if (ipos == ilen) {
        ilen = std::fread(ibuf, 1, sizeof(ibuf), stdin);
        ipos = 0;
        if (ilen == 0) return -1;
    }
    return ibuf[ipos++];
}

static inline int readInt() {
    int c = readChar();
    while (c != -1 && (c < '0' || c > '9')) c = readChar();
    int x = 0;
    while (c >= '0' && c <= '9') {
        x = x * 10 + (c - '0');
        c = readChar();
    }
    return x;
}

static inline void writeInt(int x, char end) {
    if (opos + 16 > sizeof(obuf)) {
        std::fwrite(obuf, 1, opos, stdout);
        opos = 0;
    }
    char* p = std::to_chars(obuf + opos, obuf + sizeof(obuf), x).ptr;
    *p++ = end;
    opos = p - obuf;
}

// Kahn algorithm 
static void topoSort(int n, int m, int* order) {
    for (int v = 1; v <= n; ++v) {
        head[v] = -1;
        aux[v] = 0;                           
    }
    for (int e = 0; e < m; ++e) {
        nxt[e] = head[a[e]];
        head[a[e]] = e;
        ++aux[b[e]];
    }
    int tail = 0;
    for (int v = 1; v <= n; ++v)
        if (aux[v] == 0) order[tail++] = v;
    for (int i = 0; i < tail; ++i)
        for (int e = head[order[i]]; e != -1; e = nxt[e])
            if (--aux[b[e]] == 0) order[tail++] = b[e];
}

int main() {
    int t = readInt();
    while (t--) {
        const int n = readInt(), m = readInt();
        for (int e = 0; e < m; ++e) {
            a[e] = readInt();
            b[e] = readInt();
        }
        int cnt = 0;
        for (int e = 0; e < m; ++e) {
            const int c = readInt();
            readInt();                        
            flipped[e] = (c != a[e]);
            cnt += flipped[e];
        }

        topoSort(n, m, P);
        for (int e = 0; e < m; ++e)
            if (flipped[e]) std::swap(a[e], b[e]);
        topoSort(n, m, Q);

        // A flipped edge was u -> v at first; now a[e] = v and b[e] = u
        for (int v = 1; v <= n; ++v) head[v] = aux[v] = -1;
        for (int e = 0; e < m; ++e)
            if (flipped[e]) {                  
                nxt[e] = head[b[e]];
                head[b[e]] = e;
            }
        for (int i = 0; i < n; ++i)            
            for (int e = head[Q[i]]; e != -1;) {
                const int following = nxt[e];
                nxt[e] = aux[a[e]];            
                aux[a[e]] = e;
                e = following;
            }

        writeInt(cnt, '\n');
        for (int i = 0; i < n; ++i)            
            for (int e = aux[P[i]]; e != -1; e = nxt[e]) {
                writeInt(b[e], ' ');
                writeInt(a[e], '\n');
            }
    }
    std::fwrite(obuf, 1, opos, stdout);
    return 0;
}
